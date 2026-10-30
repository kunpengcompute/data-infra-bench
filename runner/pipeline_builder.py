"""
Daft/Ray 执行路径的 pipeline 构建与运行模块。

在本基准架构中的角色：
- 接收 task JSON 中的 pipeline[] 定义，将 Data-Juicer 算子映射为 Daft DataFrame 变换链；
- 支持 Lance 列式存储与内存 synthetic_text 两种输入，作为 daft_ray 引擎的实现；
- 通过 cluster_profile 控制 materialize 策略、mapper 融合、P1 分层计时等 profiling 行为；
- 输出统一的 metrics 结构（operator_timings、api_timings、timing_breakdown），供 run_perf_suite 序列化对比。
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import daft
from daft import DataType, col

from registry import (
    OPERATOR_CATALOG,
    assert_pipeline_supported,
    resolve_filter_fn,
    resolve_mapper_fn,
    step_dj_ops,
)
from runner.native_expr import column_names
from runner.probe_timing import (
    attribute_p1_layers,
    build_micro_sample_texts,
    build_timing_profile,
    extrapolate_daft_s,
    lance_cap_ratio,
    microbench_operator,
    time_materialize_count,
)
from runner.timing_utils import (
    align_dj_ops_to_pipeline,
    build_daft_ray_timing_breakdown,
    merge_timing_metrics,
)


def _udf_parallel_opts() -> dict[str, Any]:
    """Daft UDF 并行参数（daft 0.7.2 的 `@daft.udf` 支持 concurrency/use_process/num_cpus/batch_size）。

    2026-07-20/21 消融确认：并行不是单一旋钮。`into_partitions` 控制数据分区并行，
    `concurrency=N` 把 UDF 执行切换为恰好 N 个**逻辑 actor 实例**；它不是 OS 进程数，Ray 可复用
    已有 worker 进程。N 低于负载的自然并行水平会形成封顶，N 足够高时才可能继续增益。
    纯 Python 文本链主要受 GIL 限制，`use_process=True + concurrency=N` 有效；Torch/BLAS 向量化
    同时受 partitions、actor concurrency 和算子内线程影响；ffmpeg 媒体链另看 fanout。

    因此这里只提供物理执行旋钮，不把某个旋钮写成所有 workload 的唯一并行轴。
    默认全不设 → 行为与既往完全一致。
    """
    opts: dict[str, Any] = {}
    c = os.environ.get("VOLC_UDF_CONCURRENCY", "").strip()
    if c.isdigit() and int(c) > 0:
        opts["concurrency"] = int(c)
    if os.environ.get("VOLC_UDF_USE_PROCESS", "").strip() == "1":
        opts["use_process"] = True
    b = os.environ.get("VOLC_UDF_BATCH_SIZE", "").strip()
    if b.isdigit() and int(b) > 0:
        opts["batch_size"] = int(b)
    return opts


def _batch_mapper_udf_enabled() -> bool:
    """通用 mapper 用**批** `@daft.udf` 还是**行式** `@daft.func`。

    默认 **关**（保持既有行为）；`VOLC_BATCH_MAPPER_UDF=1` 显式打开。
    另：`concurrency`/`batch_size` 只有 `@daft.udf` 支持，故一旦请求任一并行参数即隐含走批路径
    （见 `_udf_parallel_opts` 的根因说明）。

    filter 不复用此开关：Daft 0.7.2 中 `where(actor_udf)` 作为首个 actor-pool stage 会稳定挂起，
    因此 `_make_filter_udf` 保持行式；需要并发的重 filter 后续走显式、受计划形状门禁的独立入口。
    """
    if os.environ.get("VOLC_BATCH_MAPPER_UDF", "0") == "1":
        return True
    return bool(_udf_parallel_opts())


def _make_mapper_udf(fn):
    """将 Python mapper 函数包装为 Daft UDF（返回 string 列）。"""
    if _batch_mapper_udf_enabled():
        @daft.udf(return_dtype=DataType.string(), **_udf_parallel_opts())
        def udf(s):
            vals = s.to_pylist() if hasattr(s, "to_pylist") else list(s)
            if not vals:  # 空分区/空批 → 空列（同 _make_vector_mapper_udf 的防 0-series concat）
                return []
            # None 透传：行式 @daft.func 对 null 不调用 fn，批式须显式保持同语义
            return [fn(v) if v is not None else None for v in vals]

        return udf

    @daft.func(return_dtype=DataType.string())
    def udf(s: str) -> str:
        return fn(s)

    return udf


def _make_filter_udf(fn):
    """将 Python filter 包装为行式函数；全局 UDF concurrency 只作用于 mapper。

    2026-07-21 干净机复现：纯 mapper actor pool 正常，单 filter 或 filter-first 的
    `where(actor_udf)` 无首行挂起；mapper actor + 行式 filter 正常完成。故这里不再响应
    `VOLC_BATCH_MAPPER_UDF` / `VOLC_UDF_CONCURRENCY` / `VOLC_UDF_BATCH_SIZE`。
    """
    @daft.func(return_dtype=DataType.bool())
    def udf(s: str) -> bool:
        return fn(s)

    return udf


_PY_THREAD_POOL = None
_PY_THREAD_POOL_LOCK = threading.Lock()


def _py_thread_pool():
    """进程级 Python 线程池（惰性建）：给 torch 调用一个 CPython 正常注册过线程状态的执行线程。"""
    global _PY_THREAD_POOL
    if _PY_THREAD_POOL is None:
        with _PY_THREAD_POOL_LOCK:
            if _PY_THREAD_POOL is None:
                from concurrent.futures import ThreadPoolExecutor
                _PY_THREAD_POOL = ThreadPoolExecutor(max_workers=os.cpu_count() or 1,
                                                     thread_name_prefix="volc-py-udf")
    return _PY_THREAD_POOL


def _make_vector_mapper_udf(fn, *, exec_mode: str = "inline"):
    """A1：将吐 list<float> 的向量化函数包装为 Daft **批** UDF（返回 list<float32> 列）。

    与 string mapper UDF 分开——向量列不可与 string mapper 融合。写盘处 sink 声明
    vector_dim 时再 cast 成 fixed_size_list（_cast_embedding_for_lance），得 ANN-ready Lance 列。

    **必须用批 UDF（@daft.udf）而非行式 @daft.func**：真数据(100k/多分区)上游 Filter 会切出
    **空分区**，行式 list-return UDF 在空分区上会触发 Daft「Need at least 1 series to perform
    concat」(0 个 per-row series 无法 concat) 直接崩。批 UDF 显式处理空批（空→空列），
    从根上避开零 series concat。smoke(32 行单分区)不触发，故此前漏网。

    当前固定在 Daft 0.7.2 的 legacy batch API，暂不接全局 concurrency。后续迁移到
    `@daft.func.batch`/`@daft.cls` 时，需单独验证旧 `concurrency=N` 与新 `max_concurrency`
    的语义和性能差异，不能在这里机械透传。

    exec_mode（默认 inline，既有调用不变）：torch 的 `Tensor.to()` 经 pybind11 gil_scoped_acquire 给 Python
    对象加引用，在 Daft 的 Rust UDF 线程上找不到已注册的线程状态 → 新建再删除 → `tstate_delete_common`
    段错误（Ray 下重试后结果正确，但该阶段墙钟成倍增加）。
      - python_thread：把整批 fn 调用交给进程级 Python 线程池执行（CPython 创建的线程，状态已注册），
                       模型仍进程内共享，无额外进程/导入开销
      - process：UDF 进独立 Python 进程（use_process=True），彻底隔离但窗口内要付子进程启动+导入
    """
    if exec_mode not in ("inline", "python_thread", "process"):
        raise ValueError(f"exec_mode={exec_mode!r}")

    @daft.udf(return_dtype=DataType.list(DataType.float32()),
              **({"use_process": True} if exec_mode == "process" else {}))
    def udf(s):
        vals = s.to_pylist() if hasattr(s, "to_pylist") else list(s)
        if not vals:  # 空分区/空批 → 返回空列，绝不进 0-series concat
            return []
        if exec_mode == "python_thread":
            return _py_thread_pool().submit(lambda: [fn(v) for v in vals]).result()
        return [fn(v) for v in vals]

    return udf


def _make_list_mapper_udf(fn):
    """将 Python 函数包装为 Daft UDF（输入 string，返回 list[string] 列）。

    供结构算子 explode 使用：上游目录路径 → 该目录内媒体文件列表 → 后续 explode 展开行。
    """

    @daft.func(return_dtype=DataType.list(DataType.string()))
    def udf(s: str) -> list[str]:
        return fn(s)

    return udf


@daft.func(return_dtype=DataType.string())
def _ad_relkey_udf(p: str) -> str:
    """file_path → nuScenes 相对 join 键(samples/CHANNEL/xxx)。file_path 恒非 null，行式即可。
    用相对路径而非 basename：全量 nuScenes 下 basename 撞名(samples/sweeps 同名，实测 10 处)。"""
    from ops.ad_ops import nusc_rel_key
    return nusc_rel_key(p)


@daft.udf(return_dtype=DataType.string())
def _ad_assemble_udf(file_path, sample_token, channel, modality, timestamp):
    """批式组装 ad_index_json（多列；unmatched 行的 null 须显式处理，故用批 @daft.udf）。

    与 mapper 路径 dj_ad_index_real **共用** ops.ad_ops.assemble_ad_index_json，保证八键/
    枚举/空值/字段顺序完全一致（设计裁定 2026-07-22 调整④）。aligned = 该行是否 join 命中。
    """
    from ops.ad_ops import assemble_ad_index_json

    fps = file_path.to_pylist()
    n = len(fps)
    if n == 0:  # 空分区 → 空列（同 _make_vector_mapper_udf 防零 series）
        return []
    sts = sample_token.to_pylist()
    chs = channel.to_pylist()
    mds = modality.to_pylist()
    tss = timestamp.to_pylist()
    return [
        assemble_ad_index_json(fps[i], sts[i], chs[i], mds[i], tss[i], aligned=sts[i] is not None)
        for i in range(n)
    ]


def _materialize_at_end(profile: dict[str, Any]) -> bool:
    """
    判断是否采用「仅在 pipeline 末尾物化一次」策略（接近生产环境 lazy 执行）。

    materialize_policy 为 end / end_only 时返回 True：中间算子不触发 count_rows，
    所有计算延迟到最后一次 select + materialize 才执行。
    """
    return str(profile.get("materialize_policy", "per_op")).lower() in ("end", "end_only")


def _num_partitions(df: Any) -> int | None:
    """DataFrame 的分区数；拿不到就返回 None（只做观测，绝不影响执行）。

    为什么需要：`into_partitions(N)` **请求** N 个分区，但上游 `limit()` 或 Lance fragment
    数可能让实际分区数远小于 N。分区数才是并行度上限——请求值和实际值不等时，
    整条「并行度曲线」量的其实是分区数封顶，不是并行度。
    """
    for attr in ("num_partitions", "_num_partitions"):
        fn = getattr(df, attr, None)
        if callable(fn):
            try:
                return int(fn())
            except Exception:
                continue
    return None


def _ray_resources() -> dict[str, Any] | None:
    """Ray 集群总资源与当前可用资源（观测用，Ray 未初始化则 None）。

    `ray_num_cpus=N` 是否真的把 N 个 CPU 交给了 Daft，只能由 cluster_resources() 证明。
    """
    try:
        import ray

        if not ray.is_initialized():
            return None
        return {
            "cluster_cpus": ray.cluster_resources().get("CPU"),
            "available_cpus_at_plan": ray.available_resources().get("CPU"),
        }
    except Exception:
        return None


def init_daft_runner(cluster_profile: dict[str, Any] | None) -> tuple[str, float]:
    """
    初始化 Daft 执行后端（Ray 或 native）。

    返回 (runner_backend, elapsed_s)，其中 backend 为 daft_ray 或 daft_native。
    """
    profile = cluster_profile or {}
    use_ray = profile.get("use_ray", True)
    t0 = time.perf_counter()
    if not use_ray:
        return "daft_native", time.perf_counter() - t0
    addr = profile.get("ray_address")
    if addr:
        daft.set_runner_ray(address=addr)
    else:
        # Ray worker 是多进程模型。official_text_ops 会在 worker 中加载 fastText；
        # 若不限制 num_cpus，Ray 默认按全机 CPU 起 worker，容易把模型复制到几十个进程导致 OOM。
        ray_num_cpus = profile.get("ray_num_cpus")
        if ray_num_cpus:
            try:
                import ray

                desired_cpus = int(ray_num_cpus)
                if ray.is_initialized():
                    current_cpus = int(ray.cluster_resources().get("CPU", 0) or 0)
                    if current_cpus > desired_cpus:
                        ray.shutdown()
                if not ray.is_initialized():
                    # address="local" 强制起独立本地集群：忽略 RAY_ADDRESS / 机器上已有的
                    # 外部 Ray 集群（否则 "connecting to an existing cluster, num_cpus must
                    # not be provided" 报错，且并行度不可控、破坏跨机公平）。
                    ray.init(
                        address="local",
                        num_cpus=desired_cpus,
                        ignore_reinit_error=True,
                        include_dashboard=False,
                    )
            except ImportError:
                pass
        daft.set_runner_ray()
        _apply_actor_udf_timeout()
    return "daft_ray", time.perf_counter() - t0


_DEFAULT_ACTOR_UDF_READY_TIMEOUT_S = 120
_MAX_ACTOR_UDF_READY_TIMEOUT_S = 120


def _actor_udf_ready_timeout_s() -> int | None:
    """返回并发 UDF 的内部就绪上界；未启用 concurrency 时返回 None。

    该配置只覆盖 Daft 已进入 actor-pool 启动等待后的超时，**不能**替代 harness 外层墙钟上界。
    image 管线已复现一种不触发 Daft 内部 timeout 的启动前挂起，因此不再允许把内部上界放宽
    到 600s 来掩盖问题。需要更长时间的正常计算应调整外层 run timeout，而不是 actor ready timeout。
    """
    if not _udf_parallel_opts().get("concurrency"):
        return None
    raw = os.environ.get(
        "VOLC_UDF_ACTOR_TIMEOUT", str(_DEFAULT_ACTOR_UDF_READY_TIMEOUT_S)
    ).strip()
    if not raw.isdigit() or int(raw) <= 0:
        raise ValueError(
            "VOLC_UDF_ACTOR_TIMEOUT 必须是 1-120 秒的正整数；"
            "这是 actor 就绪上界，不是整条 benchmark 的运行时长"
        )
    timeout = int(raw)
    if timeout > _MAX_ACTOR_UDF_READY_TIMEOUT_S:
        raise ValueError(
            f"VOLC_UDF_ACTOR_TIMEOUT={timeout} 超过安全上界 "
            f"{_MAX_ACTOR_UDF_READY_TIMEOUT_S}s；禁止用放宽等待掩盖 actor 启动挂起"
        )
    return timeout


def _apply_actor_udf_timeout() -> None:
    """为并发 UDF 设置短 actor-ready 上界；配置不生效时 loud fail。"""
    timeout = _actor_udf_ready_timeout_s()
    if timeout is None:
        return
    try:
        daft.set_execution_config(actor_udf_ready_timeout=timeout)
    except Exception as exc:
        raise RuntimeError(
            "无法设置 Daft actor_udf_ready_timeout；并发 UDF 缺少内部启动上界，拒绝继续"
        ) from exc


def _fuse_mappers_enabled(profile: dict[str, Any]) -> bool:
    """
    是否启用 mapper 融合（fuse_mappers）。

    开启后，连续多个 mapper 算子合并为一次 with_column + 单一 UDF，
    减少 Ray 任务调度开销，模拟 fused kernel 执行路径。
    """
    return bool(profile.get("fuse_mappers", False))


def _native_length_filter_enabled(profile: dict[str, Any]) -> bool:
    """是否对 text_length_filter 使用 Daft 原生 col.length() 而非 Python UDF。"""
    return bool(profile.get("native_length_filter", False))


def _native_expressions_enabled(profile: dict[str, Any]) -> bool:
    """
    是否对可正则化的文本 mapper 使用 Daft 原生 str.replace 表达式而非 Python UDF。

    用于验证「原生表达式化」优化方向：把 row-wise Python UDF 替换为 Daft 内建
    字符串表达式，理论上可避免 per-row Python 调用与序列化开销。开启后自动关闭
    mapper 融合（改为逐算子原生表达式 / UDF 混合），并对 length filter 走原生路径。
    """
    return bool(profile.get("native_expressions", False))


def _official_text_ops_enabled(profile: dict[str, Any]) -> bool:
    """是否在 Daft UDF 中调用 DJ 官方文本算子实现（NLTK / fastText 等）。"""
    return bool(profile.get("official_text_ops", False))


def _official_media_ops_enabled(profile: dict[str, Any]) -> bool:
    """是否在 Daft UDF 中调用 DJ 官方媒体算子实现。"""
    return bool(profile.get("official_media_ops", False))


def _write_lance_in_elapsed(profile: dict[str, Any]) -> bool:
    """fair_e2e/scale 默认不把末尾 write_lance 写盘计入公平 elapsed。

    需要测入湖吞吐时，显式设置 include_write_lance_in_elapsed=true；
    这会形成单独口径，不能和 fair_e2e 主表混用。
    """
    if "include_write_lance_in_elapsed" in profile:
        return bool(profile.get("include_write_lance_in_elapsed"))
    perf_profile = str(profile.get("perf_lock_profile") or profile.get("profile_name") or "").lower()
    return perf_profile not in {"fair_e2e", "scale"}


# dj_ops → (regex_pattern, replacement)：与 ops/text_ops.py 的正则保持语义一致，
# 供 Daft 原生 col.str.replace(..., regex=True) 路径使用。
# 注：Daft 用 Rust regex 引擎，大小写不敏感以内联 (?i) 表达；whitespace 不含 strip。
_NATIVE_REGEX_MAPPERS: dict[str, tuple[str, str]] = {
    "clean_html_mapper": (r"<[^>]+>", " "),
    "clean_links_mapper": (r"(?i)https?://\S+|www\.\S+", ""),
    "clean_email_mapper": (r"[\w.+-]+@[\w.-]+\.\w+", ""),
    "whitespace_normalization_mapper": (r"\s+", " "),
    # B1：与 ops.text_ops._COPYRIGHT_RE 等价（本机 smoke 验 native==UDF，Rust 正则兼容）
    "clean_copyright_mapper": (r"(?i)(copyright\s*\(?c\)?|©|\(c\)|all rights reserved)[^\n.]*\.?", ""),
}


def _native_regex_replace_expr(field: str, pattern: str, repl: str):
    """
    构造 Daft 原生正则替换表达式，兼容不同 Daft 版本的字符串 API 拼写。

    Daft 0.7.15 实测：col(x).str.replace 无 regex 关键字、顶层 .replace 也不收 regex；
    官方文档另有顶层 Expression.regexp_replace 与 .str.replace(regex=True)。
    故按以下顺序在“构造期”尝试（regexp_replace 名字即正则语义，不会退化为字面量替换）：
      1. col(x).regexp_replace(pattern, repl)        — 0.7.x 顶层正则替换
      2. col(x).str.replace(pattern, repl, regex=True) — stable 文档签名
      3. col(x).str.regexp_replace(pattern, repl)     — 命名空间变体
    捕获 AttributeError/TypeError 逐个回退；全不可用才 loud 抛错（记为 task failed）。
    """
    expr = col(field)
    attempts: list[str] = []

    def _try(desc: str, thunk):
        try:
            return thunk()
        except (AttributeError, TypeError) as ex:
            attempts.append(f"{desc}: {ex}")
            return None

    for desc, thunk in (
        ("regexp_replace", lambda: expr.regexp_replace(pattern, repl)),
        ("str.replace(regex=True)", lambda: expr.str.replace(pattern, repl, regex=True)),
        ("str.regexp_replace", lambda: expr.str.regexp_replace(pattern, repl)),
    ):
        result = _try(desc, thunk)
        if result is not None:
            return result
    raise AttributeError("No usable Daft regex replace API; tried: " + " | ".join(attempts))


def _apply_native_regex_mapper(
    df: daft.DataFrame,
    current_field: str,
    dj_ops: str,
    seq: int = 0,
) -> tuple[daft.DataFrame, str]:
    """用 Daft 原生正则替换表达式实现正则类 mapper，避免 Python UDF 开销。"""
    pattern, repl = _NATIVE_REGEX_MAPPERS[dj_ops]
    out_field = f"_{dj_ops}_{seq}_native_out"
    df = df.with_column(out_field, _native_regex_replace_expr(current_field, pattern, repl))
    return df, out_field


# B1：字符映射类 mapper（punctuation）——一组 literal 单字符替换，链式 regexp_replace 原生实现。
_NATIVE_CHAR_MAP_MAPPERS: dict[str, tuple[tuple[str, str], ...]] = {
    "punctuation_normalization_mapper": (
        ("“", '"'), ("”", '"'), ("‘", "'"),
        ("’", "'"), ("–", "-"), ("—", "-"),
    ),
}


def _apply_native_char_map_mapper(
    df: daft.DataFrame,
    current_field: str,
    dj_ops: str,
    seq: int = 0,
) -> tuple[daft.DataFrame, str]:
    """B1：字符映射 mapper（如 punctuation）用链式 regexp_replace 原生实现。

    映射字符均为 literal 单字符（弯引号/长破折号），无正则义；与 ops.text_ops 的
    str.translate 逐条等价（本机 smoke 验）。
    """
    out_field = f"_{dj_ops}_{seq}_native_out"
    expr = col(current_field)
    for pat, repl in _NATIVE_CHAR_MAP_MAPPERS[dj_ops]:
        expr = expr.regexp_replace(pat, repl)
    return df.with_column(out_field, expr), out_field


def _apply_native_text_length_filter(
    df: daft.DataFrame,
    current_field: str,
    params: dict[str, Any] | None,
) -> daft.DataFrame:
    """用 Daft 表达式实现文本长度过滤，避免 Python UDF 开销。"""
    p = params or {}
    min_len = int(p.get("min_len", 5))
    max_len = int(p.get("max_len", 100_000))
    length = col(current_field).length()
    return df.where((length >= min_len) & (length <= max_len))


def _apply_native_words_num_filter(
    df: daft.DataFrame,
    current_field: str,
    params: dict[str, Any] | None,
) -> daft.DataFrame:
    """Daft 原生词数过滤（B1）：`regexp_count(\\S+)` 计非空白词数。

    与 Python `str.split()` 词数逐条等价（本机 smoke 验：含 Unicode/tab/换行/空串），
    避免 Python UDF。闭区间 [min_num, max_num]。
    """
    p = params or {}
    min_num = int(p.get("min_num", 1))
    max_num = int(p.get("max_num", 100_000))
    n = col(current_field).regexp_count(r"\S+")
    return df.where((n >= min_num) & (n <= max_num))


def _decoded_image_expr(field: str, blob: bool):
    """图像解码表达式：blob=True 直接 decode Lance bytes 列（C1）；否则先 download 路径/URL（B2）。

    本机 smoke 证实两条都得正确宽高；blob 路径省去 download（bytes 已在 Lance 列）。
    """
    base = col(field)
    return base.decode_image() if blob else base.download().decode_image()


def _apply_native_image_shape_filter(
    df: daft.DataFrame,
    current_field: str,
    params: dict[str, Any] | None,
    *,
    blob: bool = False,
) -> daft.DataFrame:
    """B2/C1：Daft 原生 image 宽高过滤（decode_image→image_width/height）。

    与 ops.image_ops stand-in（cv2 取 w/h）逐图等价（本机 smoke 验）。current_field =
    图像路径/URL 列（blob=False，先 download）或 Lance bytes 列（blob=True，直接 decode）。
    """
    p = params or {}
    # download()/decode 不能放进 .where() 谓词（daft 0.7.2 会 nested-tokio panic）：
    # 先在投影里物化宽高列，再对普通 int 列过滤，最后剔除临时列。
    img = _decoded_image_expr(current_field, blob)
    df = df.with_column("_img_w", img.image_width()).with_column("_img_h", img.image_height())
    df = df.where(
        (col("_img_w") >= int(p.get("min_width", 1))) & (col("_img_w") <= int(p.get("max_width", 100_000)))
        & (col("_img_h") >= int(p.get("min_height", 1))) & (col("_img_h") <= int(p.get("max_height", 100_000)))
    )
    return df.exclude("_img_w", "_img_h")


def _apply_native_image_aspect_filter(
    df: daft.DataFrame,
    current_field: str,
    params: dict[str, Any] | None,
    *,
    blob: bool = False,
) -> daft.DataFrame:
    """B2/C1：Daft 原生宽高比过滤。h<=0 排除（对齐 stand-in），ratio=w/h 闭区间。

    同 shape：decode 在投影物化，filter 只碰普通列，避免 nested-runtime panic。
    """
    p = params or {}
    img = _decoded_image_expr(current_field, blob)
    df = df.with_column("_img_w", img.image_width().cast(DataType.float64()))
    df = df.with_column("_img_h", img.image_height())
    df = df.where(
        (col("_img_h") > 0)
        & ((col("_img_w") / col("_img_h")) >= float(p.get("min_ratio", 0.1)))
        & ((col("_img_w") / col("_img_h")) <= float(p.get("max_ratio", 10.0)))
    )
    return df.exclude("_img_w", "_img_h")


def _apply_native_download(df: daft.DataFrame, field: str) -> tuple[daft.DataFrame, str]:
    """D：download_file_mapper 退场到 Daft 原生 `col.download()`。

    stand-in（ops.spec_stub_ops.dj_download_file）是 urllib UDF：把 URL 落盘、返回本地路径。
    原生 `download()` 直接产出 **bytes 列**（本地路径 / file:// / http(s) 均可，本机 smoke 验），
    与"下载→bytes→decode"的真实业务形态一致，且下游原生 image 算子会按列 dtype 自动走 blob decode
    （见 _field_is_binary）。on_error='null' 让坏 URL 出 null 而非炸整批（对齐 stand-in 的宽松语义）。
    """
    out_field = "_download_bytes"
    df = df.with_column(out_field, col(field).download(on_error="null"))
    return df, out_field


def _field_is_binary(df: daft.DataFrame, field: str) -> bool:
    """列是否为 bytes/blob（Binary）——原生 image 算子据此自动选 decode-from-blob 而非 download。"""
    try:
        return df.schema()[field].dtype == DataType.binary()
    except Exception:
        return False


def _apply_native_image_size_filter(
    df: daft.DataFrame,
    params: dict[str, Any] | None,
    *,
    size_field: str = "bytes",
) -> daft.DataFrame:
    """C1：图像文件大小过滤，用 canonical Lance 的 `bytes` 元数据列（= os.path.getsize），**不 decode**。

    与 ops.image_ops.dj_image_size_ok 等价（复用 `_size_to_bytes` 做 "1MB" 等单位换算）。
    这是 size filter 的目标态：读元数据列而非开文件，B2 遗留的 size 缺口在此补齐（依赖 bytes 列）。
    """
    from ops.image_ops import _size_to_bytes

    p = params or {}
    lo = _size_to_bytes(p.get("min_size", 1))
    hi = _size_to_bytes(p.get("max_size", 100_000_000))
    return df.where((col(size_field) >= lo) & (col(size_field) <= hi))


def _native_frame_extraction_supported(step: dict[str, Any]) -> bool:
    """原生取帧只实现 all_keyframes；其余采样方式（uniform 等）走 UDF 实现，不能静默退化成全部关键帧。"""
    if step_dj_ops(step) != "video_extract_frames_mapper":
        return False
    return str((step.get("params") or {}).get("frame_sampling_method", "all_keyframes")) == "all_keyframes"


def _apply_native_video_extract_frames(
    df: daft.DataFrame,
    path_field: str,
    params: dict[str, Any] | None,
) -> tuple[daft.DataFrame, str]:
    """B4：video_extract_frames_mapper 退场到 Daft 原生 `read_video_frames`（行倍增，两层表 objects→frames）。

    DJ stand-in 是 `mapper(→帧目录) + explode(→逐帧文件)` 两步；native 一步产帧行 DataFrame，
    带 `path` 列回连 media_objects（用 object 层 sha/rel_path 做同源锚，非帧字节——Q7 硬锁2）。

    smoke 关键发现：
      - `read_video_frames(is_key_frame=True)` **快路 buggy**，丢最后一个关键帧（9→8）；
        改为读全帧后 `.where(col("is_key_frame"))` → 正确 9，与 ffmpeg/DJ 精确一致。
      - native 强制 resize(image_height/width) → 帧像素必异于 DJ（PyAV vs ffmpeg 解码器差异，
        全帧总数也差 ~1）；故只按对象锚 + **帧计数**语义可比（compare_derived_semantic kind=count），
        绝不比帧字节。
    """
    p = params or {}
    h = int(p.get("image_height") or p.get("frame_height") or 224)
    w = int(p.get("image_width") or p.get("frame_width") or 224)
    method = str(p.get("frame_sampling_method", "all_keyframes"))
    if method != "all_keyframes":
        raise ValueError(f"原生取帧只支持 frame_sampling_method=all_keyframes，收到 {method!r}")
    # 视频路径列物化为 list[str] 交给 source 函数；保留原始顺序（一视频可产多帧行）。
    paths = [r[path_field] for r in df.select(col(path_field)).to_pylist() if r[path_field]]
    frames = daft.read_video_frames(paths, image_height=h, image_width=w)
    # 避开 is_key_frame=True 快路的丢帧 bug：读全帧后按标志过滤。
    frames = frames.where(col("is_key_frame"))
    # frames 的 `path` 列即回连键（= media_objects.file_path）；current_field 切到帧图像列。
    return frames, "data"


def _is_official_backed_mapper(
    dj_ops: str,
    *,
    official_text_ops: bool,
    official_media_ops: bool,
) -> bool:
    """该 mapper 在当前开关下是否会解析到**官方 DJ 实现**（→ 融合时作为边界）。

    注意是「该算子**确实有**官方实现」而非「开关打开了」：开关打开但算子不在官方表里时，
    resolve_mapper_fn 会回退 stand-in，此时它仍可参与融合。
    """
    if official_text_ops:
        from ops.datajuicer_official_text_ops import OFFICIAL_TEXT_MAPPERS

        if dj_ops in OFFICIAL_TEXT_MAPPERS:
            return True
    if official_media_ops:
        from ops.datajuicer_official_media_ops import OFFICIAL_MEDIA_MAPPERS

        if dj_ops in OFFICIAL_MEDIA_MAPPERS:
            return True
    return False


def _pipeline_execution_groups(
    pipeline: list[dict[str, Any]],
    *,
    fuse_mappers: bool,
    official_text_ops: bool = False,
    official_media_ops: bool = False,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """
    将 pipeline 拆分为执行组：可融合的 mapper 块与独立的 filter 步骤。

    fuse_mappers=True 时，连续 mapper 合并为 ("fused_mappers", [...]) 一组；
    每个 filter 单独成组，保证 filter 边界不被跨越。

    **按连续兼容区间融合（2026-07-20 改）**：此前 `official_text_ops/official_media_ops`
    一旦为真就**全局**关掉融合，过宽——实测 `OFFICIAL_TEXT_MAPPERS` 只有极少数算子，
    文本链上多数 mapper 根本没有官方实现、会回退 stand-in，却因链上存在官方算子而整条不融合。
    现改为：**官方实现的 mapper 单独成组充当边界**，其余连续 mapper 继续融合。
    filter / deduplicator / 向量算子仍是硬边界（语义与归因边界不变）。
    """
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    pending_mappers: list[dict[str, Any]] = []

    def flush_mappers() -> None:
        if not pending_mappers:
            return
        # A1：吐向量列的 emit_vector 算子返回 list<float>，不可与 string mapper 融合。
        has_vector = any((s.get("params") or {}).get("emit_vector") for s in pending_mappers)
        if fuse_mappers and len(pending_mappers) > 1 and not has_vector:
            groups.append(("fused_mappers", list(pending_mappers)))
        else:
            for step in pending_mappers:
                groups.append(("mapper", [step]))
        pending_mappers.clear()

    for step in pipeline:
        dj = step_dj_ops(step)
        meta = OPERATOR_CATALOG[dj]
        if meta.category == "mapper":
            if _is_official_backed_mapper(
                dj, official_text_ops=official_text_ops,
                official_media_ops=official_media_ops,
            ):
                # 官方实现的 mapper 作边界：先冲掉前面攒的可融合块，自己单独成组
                flush_mappers()
                groups.append(("mapper", [step]))
                continue
            pending_mappers.append(step)
            continue
        flush_mappers()  # filter / deduplicator 都是 mapper 边界
        groups.append((meta.category, [step]))  # "filter" | "deduplicator"
    flush_mappers()
    return groups


def _apply_execution_group(
    df: daft.DataFrame,
    current_field: str,
    group_kind: str,
    steps: list[dict[str, Any]],
    *,
    native_length_filter: bool,
    native_expressions: bool = False,
    official_text_ops: bool = False,
    official_media_ops: bool = False,
    group_idx: int = 0,
    eager_barriers: list[dict[str, Any]] | None = None,
    id_field: str | None = None,
) -> tuple[daft.DataFrame, str]:
    """对单个执行组应用变换，返回更新后的 DataFrame 与当前文本列名。

    eager_barriers：组内若有算子在构建计划时就提前物化（如原生 MinHash-LSH），把它的分段计时
    追加到这里，调用方据此计入总耗时（否则 materialize_policy=end 会把这段时间漏掉）。
    """
    if group_kind == "fused_mappers":
        # params-aware 融合：逐 step 解析（含 params），合成单个 UDF，减少 Ray stage
        fns = [
            resolve_mapper_fn(
                step_dj_ops(s),
                s.get("params"),
                use_official_text_ops=official_text_ops,
                use_official_media_ops=official_media_ops,
            )
            for s in steps
        ]

        def fused_fn(x: str, _fns=fns) -> str:
            for fn in _fns:
                x = fn(x)
            return x

        out_field = f"_fused_mappers_{group_idx}_out"
        df = df.with_column(out_field, _make_mapper_udf(fused_fn)(col(current_field)))
        return df, out_field
    if group_kind == "mapper":
        if native_expressions and _native_frame_extraction_supported(steps[0]):
            return _apply_native_video_extract_frames(df, current_field, steps[0].get("params"))
        return _apply_single_step(
            df,
            current_field,
            steps[0],
            native_expressions=native_expressions,
            official_text_ops=official_text_ops,
            official_media_ops=official_media_ops,
            seq=group_idx,
        )

    if group_kind == "deduplicator":
        return _apply_deduplicator(df, current_field, steps[0], eager_barriers=eager_barriers,
                                   id_field=id_field)

    if group_kind == "structural":
        return _apply_structural(df, current_field, steps[0], native_expressions=native_expressions)

    if group_kind == "join":
        return _apply_join(df, current_field, steps[0])

    step = steps[0]
    dj_ops = step_dj_ops(step)
    if (native_length_filter or native_expressions) and dj_ops == "text_length_filter":
        df = _apply_native_text_length_filter(df, current_field, step.get("params"))
        return df, current_field
    if native_expressions and dj_ops == "words_num_filter":
        df = _apply_native_words_num_filter(df, current_field, step.get("params"))
        return df, current_field
    if native_expressions and dj_ops == "image_shape_filter":
        # 上游若已 col.download() 产 bytes 列（Binary dtype），自动走 blob decode（免二次 download）
        df = _apply_native_image_shape_filter(
            df, current_field, step.get("params"), blob=_field_is_binary(df, current_field))
        return df, current_field
    if native_expressions and dj_ops == "image_aspect_ratio_filter":
        df = _apply_native_image_aspect_filter(
            df, current_field, step.get("params"), blob=_field_is_binary(df, current_field))
        return df, current_field
    return _apply_single_step(
        df,
        current_field,
        step,
        native_expressions=native_expressions,
        official_text_ops=official_text_ops,
        official_media_ops=official_media_ops,
        seq=group_idx,
    )


def _apply_deduplicator(
    df: daft.DataFrame,
    current_field: str,
    step: dict[str, Any],
    *,
    eager_barriers: list[dict[str, Any]] | None = None,
    id_field: str | None = None,
) -> tuple[daft.DataFrame, str]:
    """全局 barrier 去重。document_deduplicator = 按文本字段精确去重（保留唯一值）。

    Daft 0.6.8 跨版本稳妥：select(字段).distinct()；distinct 不可用时回退 groupby.agg。
    其它 deduplicator（minhash/image）后续在此扩展。
    """
    dj_ops = step_dj_ops(step)
    if dj_ops == "document_deduplicator":
        try:
            return df.select(col(current_field)).distinct(), current_field
        except Exception:
            deduped = df.groupby(col(current_field)).agg(
                col(current_field).count().alias("_dedup_n")
            )
            return deduped.select(col(current_field)), current_field

    # 显式给出 LSH 参数（DJ 参数名）→ Daft 原生五步 MinHash-LSH（runner/minhash_lsh.py）。
    # 不带参数的旧任务（text_corpus_minhash_dedup）保持下面的单 band UDF 实现不变，结果不漂移。
    if dj_ops == "document_minhash_deduplicator" and step.get("params"):
        out, stats = _apply_native_minhash_lsh(df, current_field, step["params"], id_field=id_field)
        if eager_barriers is not None:
            eager_barriers.append({"dj_ops": dj_ops, **stats})
        return out, current_field

    # minhash(文本近似) / image(aHash) 去重：算桶键 → groupby 每桶留代表行(min 确定性)
    if dj_ops == "document_minhash_deduplicator":
        from ops.text_ops import minhash_lsh_key
        key_fn = minhash_lsh_key
    elif dj_ops == "image_deduplicator":
        from ops.image_ops import image_dedup_key
        key_fn = image_dedup_key
    else:
        raise NotImplementedError(f"Unsupported deduplicator: {dj_ops}")

    key_col = f"_dedup_key_{dj_ops}"
    df = df.with_column(key_col, _make_mapper_udf(key_fn)(col(current_field)))
    try:
        df = df.groupby(col(key_col)).agg(col(current_field).min().alias(current_field))
    except Exception:
        # 回退：仅按键去重(代表行=键本身丢失原值，行数仍正确反映去重选择性)
        df = df.select(col(key_col)).distinct().with_column(current_field, col(key_col))
    return df.select(col(current_field)), current_field


def _apply_native_minhash_lsh(df: daft.DataFrame, field: str, params: dict[str, Any], *,
                              id_field: str | None) -> tuple[daft.DataFrame, dict[str, Any]]:
    """每个近重复分量保留 id_field 最小的一条，对齐 DJ 按样本下标保留首条。

    id_field 必须是冻结在输入数据里的源文档 ID（task.input.id_field）。运行期生成的 ID
    （monotonically_increasing_id 高位是分区号）随分区/分片变化，不能代表“源输入的第一条”。
    保留 id 列，供下游 sink 一并写出、按 ID 核对期望结果。
    """
    from runner.minhash_lsh import MinHashLSHParams, minhash_lsh_dedup

    if not id_field:
        raise ValueError(
            "native MinHash-LSH dedup needs a frozen source document ID: set task.input.id_field "
            "(e.g. source_doc_id from build_text_neardup_fixture.py)")
    lsh = MinHashLSHParams.from_dj_params(params)
    out, stats = minhash_lsh_dedup(df.select(col(field), col(id_field)), id_col=id_field,
                                   text_col=field, params=lsh)
    return out.select(col(field), col(id_field)), stats


def _lance_run_output(uri: str, rows: int, *, engine: str) -> dict[str, Any]:
    """本次运行写出的产物：路径 + Lance 版本号。golden 按版本打开，读到的一定是这次运行的数据。"""
    import lance

    return {"path": str(uri), "format": "lance", "version": int(lance.dataset(str(uri)).version),
            "rows": int(rows), "written_by": engine}


def _public_eager_stats(stats: dict[str, Any]) -> dict[str, Any]:
    """去掉进程内绝对时钟（t_start/t_end 只用于换算时间窗），秒数保留 6 位。"""
    return {k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in stats.items() if k not in ("t_start", "t_end")}


def _split_trailing_sink(
    pipeline: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """剥离末尾的 sink 步骤（write_lance）。返回 (sink_step|None, body_pipeline)。

    sink 只允许出现在 pipeline 末尾（入湖/写回是终止动作）；若 sink 出现在中间则 loud 报错。
    """
    if not pipeline:
        return None, pipeline
    cats = [OPERATOR_CATALOG[step_dj_ops(s)].category for s in pipeline]
    sink_idx = [i for i, c in enumerate(cats) if c == "sink"]
    if not sink_idx:
        return None, pipeline
    if sink_idx != [len(pipeline) - 1]:
        raise ValueError(
            f"sink 算子只能位于 pipeline 末尾，实际位置 {sink_idx} / 长度 {len(pipeline)}"
        )
    return pipeline[-1], pipeline[:-1]


def _clean_existing_lance_for_overwrite(uri: str) -> None:
    """真·overwrite：写前删掉已存在的本地 Lance 数据集目录。

    daft 0.7.2 的 lance sink 在目标已存在时会把新表 cast 到**旧表 schema**
    （append 语义），一旦列类型变化（如 A1 把 embedding 从 large_string 改成
    fixed_size_list）就会 `ArrowNotImplementedError: cast ... to large_utf8` 失败。
    mode=overwrite 语义即“替换数据集”，故先删旧目录，让 write_lance 建全新 schema。
    仅处理本地路径；对象存储 URI（obj://、s3:// 等）留给目标态实现。
    """
    import shutil

    if "://" in uri:  # 非本地 URI，交给目标态对象存储实现
        return
    p = Path(uri)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def _resolve_sink_uri(step: dict[str, Any], default_field: str) -> tuple[str, str, str]:
    """解析 write_lance 的输出 uri / 写模式 / 输出列名。

    output_uri 相对路径按 de_bench 根解析（与输入 fixtures 同布局）。
    """
    from paths import resolve_data_path

    params = step.get("params") or {}
    uri_rel = params.get("output_uri") or params.get("uri") or params.get("path")
    if not uri_rel:
        raise ValueError("write_lance sink 需 params.output_uri（如 fixtures/xxx.lance）")
    uri = str(resolve_data_path(uri_rel))
    mode = str(params.get("mode", "overwrite"))
    out_field = params.get("field") or default_field
    return uri, mode, out_field


def _cast_embedding_for_lance(df: daft.DataFrame, field: str, vector_dim: Any) -> daft.DataFrame:
    """A1 vector-in-Lance：embedding 输出列写盘前 cast 成定长向量。

    本机 smoke 证实：Daft 普通 `List[Float]` → Lance `large_list`、`DataType.embedding(...)`
    → Lance Daft 私有 extension，**两者都不是 Lance 可建向量索引的列**；只有
    `fixed_size_list(float32, dim)` → Lance `fixed_size_list<float>[dim]` 才 ANN-ready。
    dim 由 write_lance sink 的 `params.vector_dim` 显式声明；未声明则不 cast（非向量 sink）。
    """
    if not vector_dim:
        return df
    dim = int(vector_dim)
    if dim <= 0:
        return df
    return df.with_column(
        field, col(field).cast(DataType.fixed_size_list(DataType.float32(), dim))
    )


def _apply_structural(
    df: daft.DataFrame,
    current_field: str,
    step: dict[str, Any],
    *,
    native_expressions: bool = False,
) -> tuple[daft.DataFrame, str]:
    """结构算子（行数变换）。explode = 一行→多行。

    spec 中 VID-2⑤/VID-3a④ 的 explode 上游是抽帧/分镜 mapper，产出「目录路径」字符串列；
    这里先用 list-UDF 把目录展开成媒体文件列表列，再 DataFrame.explode 展开成每文件一行，
    current_field 切换为展开后的单文件路径列，供后续帧级 filter/向量化使用。

    Daft API（0.6.8）：DataFrame.explode(*cols) 按 list 列展开；list 为空时该行会被丢弃，
    故 expand_media_dir 对非目录/空目录回退 [path]，保证不静默丢行。

    native_expressions 下若上游已由 `read_video_frames` 直接产帧行（current_field=="data"），
    explode 已被 source 端完成 → 此步恒等，避免对帧图像列误跑 expand_media_dir。
    """
    dj_ops = step_dj_ops(step)
    if dj_ops != "explode":
        raise NotImplementedError(f"Unsupported structural op: {dj_ops}")
    if native_expressions and current_field == "data":
        return df, current_field
    from ops.video_ops import expand_media_dir

    list_col = "_explode_items"
    df = df.with_column(list_col, _make_list_mapper_udf(expand_media_dir)(col(current_field)))
    df = df.explode(col(list_col))
    return df, list_col


def _apply_join(
    df: daft.DataFrame,
    current_field: str,
    step: dict[str, Any],
) -> tuple[daft.DataFrame, str]:
    """Join 类算子。anti_join = X-1 增量 checkpoint：过滤掉已处理 key 表中的样本。

    右表（已处理 key 表）由 params.checkpoint_uri 指向的 Lance 提供；按 key 列做
    Daft anti-join，保留左表中未出现于右表的行（未处理样本）。
    checkpoint 不存在 = 首次运行（无已处理样本）→ 恒等返回（全部通过），符合增量语义。

    Daft API（0.6.8）：DataFrame.join(other, on=key, how="anti")。
    """
    dj_ops = step_dj_ops(step)
    from paths import resolve_data_path

    if dj_ops == "ad_index_lookup_join":
        # AD 样本索引对齐：left-join 列式 nuScenes 索引表 → 共用 assemble 组装 ad_index_json。
        # 替代 ad_sensor_align_mapper 的逐行 7GB dict 查（P-4 反扩展修复）。
        params = step.get("params") or {}
        idx_rel = params.get("index_uri") or params.get("right_uri")
        if not idx_rel:
            raise ValueError("ad_index_lookup_join 需 params.index_uri（nuScenes 索引 Lance 路径）")
        idx_path = resolve_data_path(idx_rel)
        if not idx_path.exists():
            # 设计裁定 2026-07-22 回退规则：声明 join 但索引缺失 → **明确失败**，不静默回退 mapper
            # （否则 A/B 结果失真）。索引由 scripts/data/build_nusc_index_lance.py 预建。
            raise FileNotFoundError(
                f"ad_index_lookup_join 索引不存在: {idx_path}；先跑 "
                "scripts/data/build_nusc_index_lance.py 建表。join 模式不静默回退。")
        base_cols = ["filename", "sample_token", "channel", "modality", "timestamp"]
        # keep_columns（可选）：额外带出的索引列 + 保留左表全部列（AD hardcase C 阶段要关系键/位姿）。
        # 缺省时行为与原先完全一致：只输出 ad_index_json。
        keep = [c for c in (params.get("keep_columns") or []) if c not in base_cols]
        right = daft.read_lance(str(idx_path)).select(*[col(c) for c in base_cols + keep])
        kkey = "_ad_relkey"
        df = df.with_column(kkey, _ad_relkey_udf(col(current_field)))
        df = df.join(right, left_on=kkey, right_on="filename", how="left")
        df = df.with_column("ad_index_json", _ad_assemble_udf(
            col(current_field), col("sample_token"), col("channel"),
            col("modality"), col("timestamp")))
        if params.get("keep_columns") is not None:
            return df, "ad_index_json"
        return df.select(col("ad_index_json")), "ad_index_json"

    if dj_ops != "anti_join":
        raise NotImplementedError(f"Unsupported join op: {dj_ops}")

    params = step.get("params") or {}
    ckpt_rel = params.get("checkpoint_uri") or params.get("right_uri") or params.get("path")
    if not ckpt_rel:
        raise ValueError("anti_join 需 params.checkpoint_uri（已处理 key 表 Lance 路径）")
    key = params.get("key") or current_field
    how = str(params.get("how", "anti"))
    ckpt_path = resolve_data_path(ckpt_rel)
    if not ckpt_path.exists():
        # 首次运行：无 checkpoint → 无已处理样本 → anti-join 对空右表恒等
        return df, current_field
    right = daft.read_lance(str(ckpt_path)).select(col(key)).distinct()
    df = df.join(right, on=key, how=how)
    return df, current_field


def _apply_single_step(
    df: daft.DataFrame,
    current_field: str,
    step: dict[str, Any],
    *,
    native_expressions: bool = False,
    official_text_ops: bool = False,
    official_media_ops: bool = False,
    seq: int = 0,
) -> tuple[daft.DataFrame, str]:
    """对 pipeline 中单步算子应用 mapper（with_column）或 filter（with_column + where）。

    seq 用于保证同一 dj_ops 在 pipeline 中多次出现时（如音频链 3 次 audio_ffmpeg_wrapped）
    生成的中间列名唯一，避免 with_column 同名列相互覆盖。
    """
    dj_ops = step_dj_ops(step)
    meta = OPERATOR_CATALOG[dj_ops]
    if meta.category == "mapper":
        params = step.get("params") or {}
        # D：download_file_mapper 退场到 Daft 原生 col.download()（产 bytes 列，下游 image 自动走 blob）
        if native_expressions and dj_ops == "download_file_mapper":
            return _apply_native_download(df, current_field)
        # A1：emit_vector 的向量化算子吐 list<float> 列（写盘 sink 再 cast fixed_size_list）
        from ops.vectorize_ops import VECTOR_EMIT_OPS, resolve_vector_fn

        if params.get("emit_vector") and dj_ops in VECTOR_EMIT_OPS:
            vec_fn = resolve_vector_fn(dj_ops, params)  # D2：文本向量恒真实现（缺库 loud fail）
            out_field = f"_{dj_ops}_{seq}_out"
            df = df.with_column(out_field, _make_vector_mapper_udf(vec_fn)(col(current_field)))
            return df, out_field
        if native_expressions and dj_ops in _NATIVE_REGEX_MAPPERS:
            return _apply_native_regex_mapper(df, current_field, dj_ops, seq=seq)
        if native_expressions and dj_ops in _NATIVE_CHAR_MAP_MAPPERS:
            return _apply_native_char_map_mapper(df, current_field, dj_ops, seq=seq)
        mapper_fn = resolve_mapper_fn(
            dj_ops,
            step.get("params"),
            use_official_text_ops=official_text_ops,
            use_official_media_ops=official_media_ops,
        )
        out_field = f"_{dj_ops}_{seq}_out"
        df = df.with_column(out_field, _make_mapper_udf(mapper_fn)(col(current_field)))
        return df, out_field
    if meta.category == "filter":
        filter_fn = resolve_filter_fn(
            dj_ops,
            step.get("params"),
            use_official_text_ops=official_text_ops,
            use_official_media_ops=official_media_ops,
        )
        flag_field = f"_{dj_ops}_{seq}_ok"
        df = df.with_column(flag_field, _make_filter_udf(filter_fn)(col(current_field)))
        df = df.where(col(flag_field))
        return df, current_field
    raise NotImplementedError(f"Unsupported category: {meta.category}")


def apply_text_pipeline(df: daft.DataFrame, text_field: str, pipeline: list[dict[str, Any]]) -> daft.DataFrame:
    """
    在已有 DataFrame 上顺序应用文本 pipeline（无计时、无融合）。

    主要用于单元测试或简单调用场景；性能基准请使用 run_daft_text_pipeline。
    """
    assert_pipeline_supported(pipeline)
    current_field = text_field
    for seq, step in enumerate(pipeline):
        df, current_field = _apply_single_step(df, current_field, step, seq=seq)
    return df.select(current_field)


def _measure_lance_scan_baseline(lance_path: Path, field: str) -> tuple[float, float]:
    """
    测量 Lance 纯扫描基线：read_lance 建 plan + select(field) 物化耗时。

    P1 分层计时时用于估算 lance_cap_ratio（I/O 在总 wall time 中的占比上限）。
    """
    t0 = time.perf_counter()
    df = daft.read_lance(str(lance_path))
    read_plan_s = time.perf_counter() - t0
    _, materialize_s = time_materialize_count(lambda: df.select(field).count_rows())
    return read_plan_s, materialize_s


def _ad_alignment_meta(pipeline: list[dict[str, Any]]) -> dict[str, Any] | None:
    """记录 AD 对齐模式到结果元数据(设计裁定 2026-07-22:alignment_mode/index 路径/行数)。

    模式由 task pipeline 声明的算子决定(唯一开关，无隐式特判/无环境覆盖)：
    含 ad_index_lookup_join → join；含 ad_sensor_align_mapper → mapper；都无 → None(非 AD，不污染)。
    join 模式顺带读索引 Lance 行数作指纹(轻量 count)，供 A/B 审计防失真。
    """
    ops = [step_dj_ops(s) for s in (pipeline or [])]
    if "ad_index_lookup_join" in ops:
        step = next(s for s in pipeline if step_dj_ops(s) == "ad_index_lookup_join")
        params = step.get("params") or {}
        idx = params.get("index_uri") or params.get("right_uri")
        meta: dict[str, Any] = {"alignment_mode": "join", "index_uri": idx}
        try:
            from paths import resolve_data_path
            meta["index_rows"] = daft.read_lance(str(resolve_data_path(idx))).count_rows()
        except Exception as exc:  # noqa: BLE001 — 索引读不到如实记，不静默
            meta["index_rows"] = None
            meta["index_error"] = f"{type(exc).__name__}: {exc}"
        return meta
    if "ad_sensor_align_mapper" in ops:
        return {"alignment_mode": "mapper"}
    return None


def run_daft_text_pipeline(
    resolved_input: dict[str, Any],
    pipeline: list[dict[str, Any]],
    *,
    cluster_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    运行 Daft/Ray 文本 pipeline 并收集完整性能指标。

    主入口：输入 resolve_task_input 的结果 + pipeline 定义，
    返回 elapsed_s、operator_timings、api_timings、timing_breakdown 等。
    """
    assert_pipeline_supported(pipeline)
    # 末尾 write_lance sink（入湖 checkpoint）单独剥离：它是终止动作，
    # 在 finalize 阶段把清洗后 df 写回 Lance 并计 finalize_s（入湖写代价），
    # body_pipeline 为去掉 sink 的算子链，正常按执行组跑。
    sink_step, body_pipeline = _split_trailing_sink(pipeline)
    profile = cluster_profile or {}
    timing_tier = str(profile.get("timing_tier", "p0")).lower()
    # end_materialize：True 时中间算子不做 count_rows，仅在末尾一次性物化（lazy 生产模式）
    end_materialize = _materialize_at_end(profile)
    id_field = resolved_input.get("id_field")
    # fuse_mappers：True 时将连续 mapper 合并为单一 fused UDF，减少调度开销
    fuse_mappers = _fuse_mappers_enabled(profile)
    native_length_filter = _native_length_filter_enabled(profile)
    # native_expressions：把正则类 mapper 改为 Daft 原生 str.replace；与 mapper 融合互斥
    native_expressions = _native_expressions_enabled(profile)
    official_text_ops = _official_text_ops_enabled(profile)
    official_media_ops = _official_media_ops_enabled(profile)
    # native_expressions 与融合互斥（前者把 mapper 换成 Daft 原生表达式，没有 Python UDF 可融）
    if native_expressions:
        fuse_mappers = False
    # official_* **不再全局关融合**：改为在 _pipeline_execution_groups 里把「确有官方实现的
    # mapper」单独成组当边界，其余连续 mapper 继续融合（2026-07-20；旧的全局关过宽——
    # OFFICIAL_TEXT_MAPPERS 覆盖极少，文本链多数 mapper 会回退 stand-in 却被整条禁用）。
    if official_text_ops or official_media_ops:
        native_expressions = False
    timing_profile = build_timing_profile(profile)
    if end_materialize:
        timing_profile["materialize_policy"] = "end"
        timing_profile["end_materialize"] = True
    if fuse_mappers:
        timing_profile["fuse_mappers"] = True
    if native_length_filter:
        timing_profile["native_length_filter"] = True
    if native_expressions:
        timing_profile["native_expressions"] = True
    if official_text_ops:
        timing_profile["official_text_ops"] = True
    if official_media_ops:
        timing_profile["official_media_ops"] = True
    include_write_lance = _write_lance_in_elapsed(profile)
    if sink_step is not None and not include_write_lance:
        timing_profile["write_lance_policy"] = "skip_for_fair_e2e"

    # --- 阶段 1：初始化 Daft/Ray 执行后端 ---
    runner_backend, ray_init_s = init_daft_runner(cluster_profile)
    field = resolved_input["field"]
    kind = resolved_input["kind"]
    total_rows = int(resolved_input.get("rows") or 0)
    micro_texts = build_micro_sample_texts(
        rows=total_rows,
        samples=resolved_input.get("samples"),
    )

    api_timings: dict[str, Any] = {
        "ray": {"api": "daft.set_runner_ray", "elapsed_s": ray_init_s},
        "lance": {},
        "daft": {},
    }
    operator_timings: list[dict[str, Any]] = []
    lance_scan_baseline_s = 0.0

    # --- 阶段 2：加载输入数据（Lance 或 synthetic_text） ---
    if kind == "lance":
        lance_path = Path(resolved_input["lance_path"])
        dataset_uri = str(lance_path)
        t0 = time.perf_counter()
        df = daft.read_lance(str(lance_path))
        read_plan_s = time.perf_counter() - t0
        df = df.select(field, *([id_field] if id_field else []))
        input_rows = total_rows or int(resolved_input.get("rows") or 0)
        # golden 快速档：VOLC_INPUT_ROW_CAP 限制 lance 输入行数。golden 验产物契约(维度/parent/
        # 指纹/行数>0)，代表性样本足够；scale 规模证据由 freeze 单独读全量 fixture，不受此影响
        # （设计 「golden=功能 / scale=规模」分层）。默认不设=全量，不改既有行为。
        _row_cap = os.environ.get("VOLC_INPUT_ROW_CAP", "").strip()
        if _row_cap:
            try:
                _capn = int(_row_cap)
            except ValueError:
                _capn = 0
            if _capn > 0:
                df = df.limit(_capn)
                if not input_rows or input_rows > _capn:
                    input_rows = _capn
        if end_materialize and input_rows > 0:
            # end_materialize 下跳过输入 count：行数已知，避免提前触发 Lance 扫描
            lance_materialize_s = 0.0
        else:
            input_rows, lance_materialize_s = time_materialize_count(lambda: df.count_rows())
        api_timings["lance"] = {
            "api": "daft.read_lance",
            "read_plan_s": read_plan_s,
            "materialize_s": lance_materialize_s,
            "elapsed_s": read_plan_s + lance_materialize_s,
        }
        if timing_tier == "p1" and not end_materialize:
            # P1：测量纯 Lance 扫描基线，供后续 lance_cap_ratio 分层归因
            _, scan_mat_s = _measure_lance_scan_baseline(lance_path, field)
            lance_scan_baseline_s = scan_mat_s
            api_timings["lance"]["scan_baseline_s"] = scan_mat_s
    elif kind == "synthetic_text":
        t0 = time.perf_counter()
        df = daft.from_pydict({field: resolved_input["data"]})
        input_rows = len(resolved_input["data"])
        api_timings["daft"]["from_pydict_s"] = time.perf_counter() - t0
        dataset_uri = resolved_input.get("dataset_uri", "synthetic://in-memory")
    elif kind == "file_manifest":
        t0 = time.perf_counter()
        df = daft.from_pydict({field: resolved_input["data"]})
        input_rows = len(resolved_input["data"])
        api_timings["daft"]["from_pydict_s"] = time.perf_counter() - t0
        dataset_uri = resolved_input.get("dataset_uri", "file://generated")
    else:
        raise NotImplementedError(f"Unsupported input kind for daft: {kind}")

    # --- 并行度旋钮：into_partitions 把输入切成 N 块，才能让 N 个 Ray worker 真正并行 ---
    # 关键（2026-07-08 并行度 sweep 发现）：只设 ray_num_cpus 撑大集群、但输入是 read_lance().limit()
    # 的单分区时，只有 1 个 task → N 个 CPU 空转 → elapsed 对 N 全平。真正的数据并行轴是分区数。
    # 属 OBS 文档 §6.4.2「Daft 运行时读分区=调优轴」，仅当 profile 显式给出才生效，默认不改行为。
    _daft_t = api_timings.setdefault("daft", {})
    _daft_t["num_partitions_before"] = _num_partitions(df)
    _into = profile.get("into_partitions")
    if _into:
        try:
            _np_parts = int(_into)
        except (TypeError, ValueError):
            _np_parts = 0
        if _np_parts > 0:
            df = df.into_partitions(_np_parts)
            _daft_t["into_partitions"] = _np_parts
    # 埋点：请求的分区数不等于实际分区数，就说明 into_partitions 没真的切开
    # （2026-07-10：吞吐在 N=16→48 完全不变、有效并发两机都卡在 ~9，怀疑分区数被上游 limit()
    #  或 Lance fragment 数封顶。requested != actual 即坐实。）
    _daft_t["num_partitions_actual"] = _num_partitions(df)
    _daft_t["ray_resources"] = _ray_resources()

    # --- 阶段 3：按执行组遍历 pipeline，应用算子并（可选）逐组物化 ---
    prev_materialize_wall_s = 0.0
    last_materialize_wall_s = 0.0
    current_field = field
    execution_groups = _pipeline_execution_groups(
        body_pipeline,
        fuse_mappers=fuse_mappers,
        official_text_ops=official_text_ops,
        official_media_ops=official_media_ops,
    )
    # op_boundaries 时间线:记录每组 materialize 的真实执行窗口(perf_counter 偏移)。
    # 懒执行下算子计算就发生在 count_rows 内,故 [count_rows 前, count_rows 后] = 该组真实窗口。
    # 配合 timeline_t0_epoch,让进程树采样器(epoch)能按算子时间窗切片做 RSS/CPU 辅助归因。
    # 单算子 bench=单窗口(干净);多算子 pipeline=逐组窗口(辅助);end_materialize 无中间窗口。
    timeline_t0 = time.perf_counter()
    timeline_t0_epoch = time.time()
    eager_barriers: list[dict[str, Any]] = []

    for group_idx, (group_kind, steps) in enumerate(execution_groups):
        n_eager_before = len(eager_barriers)
        df, current_field = _apply_execution_group(
            df,
            current_field,
            group_kind,
            steps,
            native_length_filter=native_length_filter,
            native_expressions=native_expressions,
            official_text_ops=official_text_ops,
            official_media_ops=official_media_ops,
            group_idx=group_idx,
            eager_barriers=eager_barriers,
            id_field=id_field,
        )
        group_eager = eager_barriers[n_eager_before:]
        group_eager_s = sum(x["eager_total_s"] for x in group_eager)
        if end_materialize:
            # end_materialize：中间不物化，elapsed 记为 0，wall time 累积到最后 finalize
            materialize_wall_s = prev_materialize_wall_s
            group_elapsed_s = 0.0
            group_start_offset_s = group_end_offset_s = None
        else:
            # per_op 模式：每组执行后立即用 collect() 强制物化并缓存，增量 wall time 归属本组算子。
            # 关键：必须用 collect() 而非 count_rows()。count_rows() 只需行数，Daft 优化器会把
            # cardinality-preserving 的 mapper UDF 列剪枝(mapper 1:1 不改行数)→算子根本不执行，
            # 导致 op 窗口失真(曾测得 audio 真跑 105s 但窗口仅 0.85s)。collect() 物化全部列的
            # 真实值 → 强制 mapper UDF 在本窗口内执行。filter 的 where 改基数本就会触发其 UDF。
            # 同时 df=df.collect() 缓存结果：下一组在已物化分区上增量构建，本组 wall 即自身耗时
            # (不再像 count_rows 每组从头重算需累减 prev)；finalize 在缓存 df 上 count 近零。
            group_start_offset_s = time.perf_counter() - timeline_t0
            df = df.collect()
            group_end_offset_s = time.perf_counter() - timeline_t0
            group_elapsed_s = max(group_end_offset_s - group_start_offset_s, 0.0)
            materialize_wall_s = prev_materialize_wall_s + group_elapsed_s
            prev_materialize_wall_s = materialize_wall_s
            last_materialize_wall_s = group_elapsed_s

        for step_index, step in enumerate(steps):
            dj_ops = step_dj_ops(step)
            meta = OPERATOR_CATALOG[dj_ops]
            if end_materialize:
                # 提前物化的 barrier（如原生 MinHash-LSH）在末尾 finalize 之外真实花了时间，记到本算子
                op_elapsed_s = group_eager_s if step_index == 0 else 0.0
            elif group_kind == "fused_mappers":
                # fused 组：wall time 仅记在第一个 mapper（leader），其余记 0
                op_elapsed_s = group_elapsed_s if step_index == 0 else 0.0
            else:
                op_elapsed_s = group_elapsed_s + (group_eager_s if step_index == 0 else 0.0)

            op_record: dict[str, Any] = {
                "dj_ops": dj_ops,
                "category": meta.category,
                "order": len(operator_timings),
                "elapsed_s": op_elapsed_s,
                "materialize_wall_s": materialize_wall_s,
                "daft_apis": ["DataFrame.where", "col.length"]
                if native_length_filter and dj_ops == "text_length_filter"
                else (
                    ["DataFrame.with_column", "DataFrame.explode"]
                    if meta.category == "structural"
                    else ["DataFrame.read_lance", "DataFrame.join"]
                    if meta.category == "join"
                    else ["DataFrame.with_column", "DataFrame.where"]
                    if meta.category == "filter"
                    else ["DataFrame.with_column"]
                ),
            }
            if group_kind == "fused_mappers":
                op_record["execution_group"] = "fused_mappers"
                op_record["execution_group_leader"] = step_index == 0
            # per_op 模式下记录真实执行窗口(同组算子共享该窗口,Daft 融合下这是可观测的最细粒度)
            if group_start_offset_s is not None:
                op_record["start_offset_s"] = round(group_start_offset_s, 6)
                op_record["end_offset_s"] = round(group_end_offset_s, 6)
            if group_eager and step_index == 0:
                eager_start = min(x["t_start"] for x in group_eager) - timeline_t0
                eager_end = max(x["t_end"] for x in group_eager) - timeline_t0
                op_record["start_offset_s"] = round(eager_start, 6)
                op_record["end_offset_s"] = round(eager_end if group_end_offset_s is None else group_end_offset_s, 6)
                op_record["eager_barrier"] = [_public_eager_stats(x) for x in group_eager]

            # --- P1 分层计时：microbench 外推 + Ray/Lance/Daft 启发式归因 ---
            # 仅文本 mapper/filter 适用文本 micro 样本外推；barrier/structural（去重/explode）
            # 不在文本样本上 microbench（会把视频/去重算子喂文本字符串），跳过。
            if timing_tier == "p1" and meta.category in ("mapper", "filter"):
                micro_s, micro_n = microbench_operator(step, micro_texts)
                daft_est = extrapolate_daft_s(micro_s, micro_n, input_rows or total_rows)
                if end_materialize:
                    # end_materialize 无 per-op wall time，仅用 microbench 外推估计 daft 算子耗时
                    op_record["layer_timings"] = attribute_p1_layers(
                        elapsed_s=daft_est,
                        daft_micro_est_s=daft_est,
                        lance_cap_ratio=0.0,
                    )
                    op_record["timing_method"] = "p1_microbench_extrapolated"
                    op_record["timing_notes"] = "end_materialize: elapsed_s=0; see daft_extrapolated_s"
                    op_record["daft_extrapolated_s"] = round(daft_est, 6)
                else:
                    # per_op 模式：用 Lance 扫描基线占比 cap 未归因 wall time 中的 I/O 部分
                    cap = lance_cap_ratio(lance_scan_baseline_s, last_materialize_wall_s)
                    op_record["layer_timings"] = attribute_p1_layers(
                        elapsed_s=op_elapsed_s,
                        daft_micro_est_s=daft_est,
                        lance_cap_ratio=cap,
                    )
                    op_record["timing_method"] = "p1_heuristic"
                    op_record["microbench_s"] = round(micro_s, 6)
                    op_record["daft_extrapolated_s"] = round(daft_est, 6)

            operator_timings.append(op_record)

    # --- 阶段 4：最终物化，得到 output_rows ---
    run_outputs: dict[str, dict[str, Any]] = {}
    if sink_step is not None and include_write_lance:
        # write_lance 入湖 sink：把清洗后 df 写回 Lance，finalize_s = 入湖写代价。
        # output_rows 由回读 Lance 得到（同时验证写成功）。
        uri, mode, out_field = _resolve_sink_uri(sink_step, current_field)
        df = df.select(col(current_field).alias(out_field),
                       *([col(id_field)] if id_field and id_field in column_names(df) else []))
        # A1：embedding sink 声明 vector_dim 时 cast 成 fixed_size_list，保证 Lance 可建向量索引
        df = _cast_embedding_for_lance(df, out_field, (sink_step.get("params") or {}).get("vector_dim"))
        if mode == "overwrite":
            # 真·overwrite：避免 daft lance sink 把新列 cast 到旧表 schema（列类型变更时会失败）
            _clean_existing_lance_for_overwrite(uri)
        t0 = time.perf_counter()
        df.write_lance(uri, mode=mode)
        finalize_s = time.perf_counter() - t0
        output_rows = daft.read_lance(uri).count_rows()
        run_outputs["main"] = _lance_run_output(uri, output_rows, engine="daft_ray")
        # finalize_s 即「入湖写代价」，与非 sink 路径的 select+count finalize 同位，
        # 让 total_elapsed / timing_breakdown 现有逻辑一致处理（不另记 operator_timings，
        # 否则 per_op 模式会与末尾 + finalize_s 重复计）。
        api_timings["daft"]["write_lance_s"] = finalize_s
        api_timings["daft"]["select_and_materialize_s"] = finalize_s
        api_timings["lance"]["write_uri"] = uri
        api_timings["lance"]["write_mode"] = mode
    elif sink_step is not None:
        # fair_e2e/scale 对称口径：DJ native 默认 skip_export=True，不写输出文件；
        # Daft 也不把 write_lance sink 写盘计入公平 elapsed，只用 count_rows 触发同一条算子链。
        uri, mode, out_field = _resolve_sink_uri(sink_step, current_field)
        df = df.select(col(current_field).alias(out_field))
        output_rows, finalize_s = time_materialize_count(lambda: df.count_rows())
        api_timings["daft"]["select_and_materialize_s"] = finalize_s
        api_timings["daft"]["write_lance_s"] = 0.0
        api_timings["daft"]["write_lance_skipped_for_fair_e2e"] = True
        api_timings["lance"]["write_uri"] = uri
        api_timings["lance"]["write_mode"] = mode
        api_timings["lance"]["write_policy"] = "skipped_for_fair_e2e"
    else:
        df = df.select(current_field)
        output_rows, finalize_s = time_materialize_count(lambda: df.count_rows())
        api_timings["daft"]["select_and_materialize_s"] = finalize_s

    # --- 阶段 5：汇总总耗时与 timing_breakdown ---
    lance_read_s = float(api_timings.get("lance", {}).get("elapsed_s") or 0.0)
    if end_materialize:
        # end_materialize 总耗时 = ray_init + lance_read + 提前物化的 barrier + 单次 finalize
        total_elapsed = ray_init_s + lance_read_s + sum(x["eager_total_s"] for x in eager_barriers) + finalize_s
    else:
        total_elapsed = (
            ray_init_s
            + lance_read_s
            + sum(x["elapsed_s"] for x in operator_timings)
            + finalize_s
        )

    metrics: dict[str, Any] = {
        "elapsed_s": total_elapsed,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "pipeline_ops": [step_dj_ops(s) for s in pipeline],
        "impl": (
            "official-dj-udf"
            if official_text_ops or official_media_ops
            else "stand-in-native-expr"
            if native_expressions
            else "stand-in-fused"
            if fuse_mappers
            else "stand-in"
        ),
        "runner_backend": runner_backend,
        "dataset_uri": dataset_uri,
        "stage_elapsed_s": [x["elapsed_s"] for x in operator_timings],
        "execution_stages": len(execution_groups),
        # op_boundaries:每算子真实执行窗口(相对 timeline_t0_epoch),供采样器按窗切片归因 RSS/CPU。
        "op_boundaries": [
            {"order": o["order"], "dj_ops": o["dj_ops"],
             "start_offset_s": o["start_offset_s"], "end_offset_s": o["end_offset_s"]}
            for o in operator_timings if "start_offset_s" in o
        ],
        "timeline_t0_epoch": timeline_t0_epoch,
    }
    if eager_barriers:
        metrics["eager_barriers"] = [_public_eager_stats(x) for x in eager_barriers]
    if run_outputs:
        metrics["run_outputs"] = run_outputs
    if fuse_mappers or native_length_filter or native_expressions or official_text_ops or official_media_ops:
        metrics["timing_profile"] = timing_profile
    elif timing_tier == "p1":
        metrics["timing_profile"] = timing_profile

    _align_meta = _ad_alignment_meta(pipeline)
    if _align_meta is not None:
        metrics["ad_alignment"] = _align_meta

    ray_init_s = float(api_timings["ray"]["elapsed_s"])
    timing_breakdown = build_daft_ray_timing_breakdown(
        total_s=total_elapsed,
        ray_init_s=ray_init_s,
        lance_read_s=lance_read_s,
        finalize_s=finalize_s,
        operator_timings=operator_timings,
        end_materialize=end_materialize,
    )
    return merge_timing_metrics(
        metrics,
        operator_timings=operator_timings,
        api_timings=api_timings,
        timing_breakdown=timing_breakdown,
    )
