"""
文本向量化算子（Daft UDF 路径）。

对应业务用例 Common Crawl / RedPajama 文本处理链的末步「向量化」：
对清洗后的文本计算句向量（embedding）。这是一个 **模型型、计算密集** 的算子，
矩阵运算（BLAS/SIMD）对 CPU 架构敏感，是 ARM(Kunpeng920) vs x86(9654) 跨架构
对比里最有价值的 workload 之一。

实现要点：
- 真实模型（默认 sentence-transformers all-MiniLM-L6-v2），不做"假向量化"占位；
- 模型按进程单例缓存 + **warm-once 锁**（按模型键上锁、锁内二次检查），避免每行重载，
  且防 Daft 线程池启动期「N 线程并发加载同模型」的踩踏（P-4 实测踩踏抬 peak RSS 4.7-5.8GB）；
  每 worker 每模型只构建一次，故跨机基准须配合 ray_num_cpus 限 worker 数防 OOM；
- 缺依赖/模型时 **loud 失败**（不静默退化），保证基准口径诚实；
- 为契合 string-mapper 流水线，返回紧凑字符串（向量维度），真正成本在 model.encode。

Data-Juicer 核心没有标准 embedding mapper，故本算子为 Daft 栈专属：
跨机对比跑在 Daft+Ray+Lance 栈上；DJ native 锚点只覆盖其 3 个原生文本算子。
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

# 强制离线加载模型。benchmark 运行时**绝不能联网拉 HF**：网络受限时，
# 联网 HEAD 请求失败会让 huggingface_hub 的 http_backoff 反复重试，单 worker 卡数分钟，
# 多 worker 时会把 vectorize 拖慢数倍甚至随机失败。
# 这些 env 必须在 transformers/huggingface_hub 首次 import 之前设好，故置于模块顶层。
# setdefault：外部若显式要联网(HF_HUB_OFFLINE=0)则尊重之，但默认离线。
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_k, "1")


def _model_cache_roots() -> list[Path]:
    """本地模型缓存的候选根目录。

    依次为 `$DATA_JUICER_MODELS_CACHE`、`$VOLC_DE_BENCH_ROOT/models`、与数据根同级的
    `de_bench/models`（与 paths.dj_source_root 同一约定）。都找不到时交给已强制离线的 HF cache，
    未命中即报错，不联网下载。
    """
    roots: list[Path] = []
    mc = os.environ.get("DATA_JUICER_MODELS_CACHE", "").strip()
    if mc:
        roots.append(Path(mc))
    de = os.environ.get("VOLC_DE_BENCH_ROOT", "").strip()
    if de:
        roots.append(Path(de) / "models")
        roots.append(Path(de).parent / "de_bench" / "models")  # 同级袋子
    return roots


def _resolve_model_path(model_name: str) -> str:
    """优先用本地已下载的模型目录（离线场景：预先下载到此处）。

    解析顺序：① model_name 本身已是存在的本地目录 → 原样用；
    ② 各候选根下 `<root>/<name>` 存在 → 用本地目录；③ 否则原样返回 name，
    交给（已强制离线的）HF cache 解析——命中默认缓存则加载，未命中则快速离线报错。
    """
    if os.sep in model_name and Path(model_name).is_dir():
        return model_name
    for r in _model_cache_roots():
        cand = r / model_name
        if cand.is_dir():
            return str(cand)
    return model_name


# ── 模型进程级缓存 + warm-once 锁（P-4 资源优化，非提速）────────────────────────
# 背景：Daft 单进程线程池并发执行 UDF 时，N 线程会在启动期**同时**进
# 加载路径；旧 `@lru_cache` 不对并发 miss 上锁 → N 份模型并发构建(踩踏)，peak RSS 抬到
# 4.7-5.8GB、白烧 135-236 CPU 秒(墙钟只占 ~2.4%，故这是内存/CPU 优化，不宣称提速)。
# 修法：按 **模型键(model_name = 进程内的模型配置键)** 各持一把锁，锁内二次检查缓存 →
# 同模型的并发首加载被串成 1 次；不同模型各自的锁互不阻塞(不会一把全局锁挡住未来别的模型)。
_MODEL_CACHE: dict[str, Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()          # 只护 _MODEL_CACHE / _KEY_LOCKS 这两张表(短临界区)
_KEY_LOCKS: dict[str, threading.Lock] = {}


def _key_lock(model_name: str) -> threading.Lock:
    """取该模型键专属锁（按需创建）；不同 model_name → 不同锁，互不阻塞。"""
    with _MODEL_CACHE_LOCK:
        lk = _KEY_LOCKS.get(model_name)
        if lk is None:
            lk = threading.Lock()
            _KEY_LOCKS[model_name] = lk
        return lk


def _load_model(model_name: str):
    """进程级单例加载 embedding 模型（warm-once，线程安全）。

    快路径无长锁读缓存；慢路径按模型键上锁、**锁内二次检查**再真正 `_build_model`。
    加载失败 → 异常随 `with` 释放锁、**不写缓存** → 下次调用可重试(符合验收:失败释放可重试)。
    """
    hit = _MODEL_CACHE.get(model_name)         # 快路径：dict.get 在 CPython 为原子读
    if hit is not None:
        return hit
    with _key_lock(model_name):                # 同模型并发首加载在此串行
        hit = _MODEL_CACHE.get(model_name)     # 锁内二次检查：等锁期间别的线程可能已建好
        if hit is not None:
            return hit
        model = _build_model(model_name)       # 真正加载 + emit；失败抛出(锁释放、缓存不写)
        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE[model_name] = model
        return model


def _reset_model_cache() -> None:
    """仅供测试：清空进程级模型缓存与键锁表。"""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
        _KEY_LOCKS.clear()


def _build_model(model_name: str):
    """真正构建 embedding 模型（无缓存、无锁）；缺依赖时 loud 失败。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as ex:  # pragma: no cover - 依赖仅在完整环境中安装
        raise RuntimeError(
            "vectorize_mapper 需要 sentence-transformers，请在 benchmark 环境安装："
            "pip install sentence-transformers。原始错误：" + str(ex)
        )
    path = _resolve_model_path(model_name)
    localized = os.sep in path  # 解析到了本地目录（含分隔符）；否则是裸 name，只能碰 HF cache
    # P-4 归因探针：记本次**真实构建**的时延/RSS。上游 `_load_model` 已用按模型键的 warm-once 锁
    # 把同模型的并发首加载串成 1 次，故此处对每个模型键每进程应只触发一次(踩踏已消除)；
    # 若仍出现 load_seq_in_proc>1，说明缓存被清或换了模型键。gated VOLC_MODEL_LOAD_DIAG，未设零开销。
    from ops._model_load_probe import _rss_mb, emit_model_load
    _rss0 = _rss_mb()
    _t0 = time.perf_counter()
    # CPU 基准显式钉 device=cpu；**model_kwargs.low_cpu_mem_usage=False 是关键**：新 transformers
    # (4.5x) 默认在 meta device 懒建权重，SentenceTransformer 随后 .to("cpu") 无法从 meta 拷贝→
    # "Cannot copy out of meta tensor"。禁 low_cpu_mem_usage 让权重直接落 CPU。旧版不认这些 kwarg
    # 时回退朴素构造（loud fail 交给真正缺依赖/缺模型）。
    try:
        model = SentenceTransformer(path, device="cpu",
                                    model_kwargs={"low_cpu_mem_usage": False})
    except TypeError:
        model = SentenceTransformer(path)
    except Exception as ex:
        # 已强制离线：这里的失败 = 本地缓存没有该模型，而不是网络问题。给出可操作的 loud fail，
        # 别让调用方看到 sentence-transformers 深处的 meta-tensor/None 迷惑 traceback。
        if not localized:
            searched = "、".join(str(r) for r in _model_cache_roots()) or "(未设 DATA_JUICER_MODELS_CACHE / VOLC_DE_BENCH_ROOT)"
            raise FileNotFoundError(
                f"向量化模型 {model_name!r} 未在本地缓存找到（已强制离线，benchmark 不联网拉 HF）。"
                f"已查本地根：{searched}。修法：把模型目录放到其一，"
                f"或 export DATA_JUICER_MODELS_CACHE=<含 {model_name}/ 的路径>。原始错误：{type(ex).__name__}: {ex}"
            ) from ex
        raise
    emit_model_load(model_name, time.perf_counter() - _t0, _rss0, _rss_mb())
    return model


def dj_vectorize(
    s: str,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    normalize: bool = True,
) -> str:
    """计算句向量并返回紧凑字符串（维度）；真实成本在 encode。"""
    if not s:
        return "dim=0"
    if os.environ.get("VOLC_FAKE_GPU_OPS") == "1":
        return "dim=16;stub=1"
    model = _load_model(model_name)
    vec = model.encode(
        s,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return f"dim={len(vec)}"


def dj_bge_vectorize_real(
    s: str,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    normalize: bool = True,
    **_: object,
) -> str:
    """真实句向量（完全仿真业务口径，**不受** VOLC_FAKE_GPU_OPS 短路）。

    默认用**本地已缓存**的 `all-MiniLM-L6-v2`（在 `$DATA_JUICER_MODELS_CACHE`
    / `$VOLC_DE_BENCH_ROOT/models` 下，离线加载，不联网下载）；如本地另有
    BGE/其它 embedding 模型，传 model_name 即可切换。成本落在 model.encode 的
    BLAS/SIMD 矩阵运算，对 CPU 架构敏感，是 ARM(Kunpeng920) vs x86(9654) 跨架构
    对比里最有价值的 CPU workload 之一，故即便 GPU 算子占位口径下也必须真算。
    模型走 `_resolve_model_path` 本地缓存优先；缺依赖/模型 loud 失败，不静默退化。
    返回维度字符串以契合 string-mapper 流水线；若要把真实向量写入 Lance 做向量
    湖检索，另接 vector sink。
    """
    if not s:
        return "dim=0"
    model = _load_model(model_name)
    vec = model.encode(str(s), normalize_embeddings=normalize, show_progress_bar=False)
    return f"dim={len(vec)}"


MapperFn = Callable[[str], str]

VECTORIZE_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "vectorize_mapper": dj_vectorize,
}


# ---- A1 vector-in-Lance：吐真向量列（list<float>）而非维度字符串 ----
# 触发：vectorize step params.emit_vector=true（显式，不扰动 string-baseline 任务）。
# 写盘处 sink.vector_dim 声明后 cast 成 fixed_size_list → Lance ANN-ready。

def _stub_vector(text: str, dim: int) -> list[float]:
    """确定性 mock 向量(GPU/embedding 占位,无模型):按 input+seed+mock 版本确定性生成、单位归一,
    与真实 embedding 同类型/维度/归一口径(Mock 规范 §三.2)。仅走通 vector-in-Lance 链路
    (列类型/cast/建索引),不作语义/性能声明;真实语义向量走 official 路径 model.encode。"""
    from ops.mock_provenance import mock_vector
    return mock_vector(text or "", int(dim))


def _stub_vector_legacy(text: str, dim: int) -> list[float]:
    import hashlib
    import struct

    out: list[float] = []
    seed = hashlib.sha256((text or "").encode("utf-8")).digest()
    i = 0
    while len(out) < dim:
        block = hashlib.sha256(seed + i.to_bytes(4, "little")).digest()
        for j in range(0, len(block), 4):
            if len(out) >= dim:
                break
            out.append(struct.unpack("<I", block[j : j + 4])[0] / 2 ** 32)
        i += 1
    return out[:dim]


# 已接真实现的文本向量算子（D2：core 走真句向量，非 stub）
_REAL_TEXT_VECTOR_OPS = frozenset({"bge_vectorize_mapper", "vectorize_mapper"})
# 默认模型维度（all-MiniLM-L6-v2 = 384）；sink.vector_dim 须与之一致。
DEFAULT_BGE_MODEL = "all-MiniLM-L6-v2"
DEFAULT_BGE_DIM = 384


def dj_bge_vectorize_vec(
    s: str,
    *,
    dim: int = DEFAULT_BGE_DIM,
    model_name: str = DEFAULT_BGE_MODEL,
    normalize: bool = True,
    **_: object,
) -> list[float]:
    """真实句向量，返回定长 list<float>（长度=声明 dim，须等于模型维度）。

    D2：core vectorize 必须真 model.encode，**缺库/缺模型 loud fail**（不静默退 stub）。
    空串 → 定长零向量（与非空同 dim，避免 Lance schema 维度漂移）；模型输出维度 != 声明 dim
    也 loud fail（强制 sink.vector_dim 与模型一致）。
    """
    d = int(dim)
    if not s:
        return [0.0] * d
    model = _load_model(model_name)  # 缺 sentence-transformers / 模型缓存 → 抛（loud fail）
    vec = model.encode(str(s), normalize_embeddings=normalize, show_progress_bar=False)
    out = [float(x) for x in vec]
    if len(out) != d:
        raise ValueError(
            f"model {model_name!r} 输出维度 {len(out)} != 声明 vector_dim {d}；"
            "更新 task sink.vector_dim / step.dim 与模型一致（core 向量不得截断/填充伪造）"
        )
    return out


def resolve_vector_fn(dj_ops: str, params: dict | None):
    """A1/D2：解析吐 list<float> 的向量化函数。

    文本向量算子（bge/vectorize）→ **真实 model.encode**（缺库 loud fail，非 stub）。
    其余 emit_vector 算子（image_clip 等 GPU 向量，engine_best、不进 core）→ 占位向量，
    仅用于走通 vector-in-Lance schema 链路，不作语义/性能声明。
    """
    p = params or {}
    dim = int(p.get("dim", DEFAULT_BGE_DIM))
    model_name = p.get("model_name", DEFAULT_BGE_MODEL)
    if dj_ops in _REAL_TEXT_VECTOR_OPS:
        return lambda s: dj_bge_vectorize_vec(s, dim=dim, model_name=model_name)
    from ops.mock_provenance import mock_input_id
    # 非 core GPU 向量占位（image_clip 等）：输入 ID 与机器无关（数据根相对路径 / 内容哈希）
    return lambda s: _stub_vector(mock_input_id(s), dim)


# 支持 emit_vector 的 dj_ops（其余 vectorize 变体后续在此扩展）
VECTOR_EMIT_OPS = frozenset(
    {"bge_vectorize_mapper", "vectorize_mapper", "image_clip_vectorize_mapper"}
)
