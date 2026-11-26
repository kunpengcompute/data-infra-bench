"""GPU/NPU 推理算子的 **诚实 Mock**:provenance + 确定性内容(Mock 规范 §三.2,设计裁定 2026-07-30)。

**Mock 只验数据工程链路能否编排/传字段/入湖,绝不替代真实推理性能、不冒充"模型已跑通"。**
允许范围仅 `engine_best` 里尚未接真 GPU/NPU 的 5 环节(图像美学/图文相似/CLIP/视频美学/VLM 字幕);
`core_business` 11 条与 PDF 的 OCR/解析/384 向量必须真实现,不得 mock。

按规范口径:
- 输出字段/类型/维度与目标模型合同一致;**内容按 input_id + 固定 seed + Mock 版本确定性生成**;
- 时延默认 0ms(不 sleep,不比硬件算力);
- 每条结果可查 provenance:`implementation=mock` + mock_version + seed + 目标模型 + 时延模式。
"""
from __future__ import annotations

import functools
import hashlib
import math
import os

MOCK_VERSION = "mock.v1"

# 5 个 GPU/NPU 环节 → 目标模型名 + 输出合同(报告据此标注,禁止简称"已跑通")
MOCK_OP_MODELS: dict[str, dict[str, str]] = {
    "image_clip_vectorize_mapper": {"target_model": "CLIP-ViT-B/32", "output_contract": "fixed_size_list<float>[dim]"},
    "image_aesthetics_filter": {"target_model": "aesthetic-predictor-v2", "output_contract": "score->bool"},
    "image_text_similarity_filter": {"target_model": "CLIP-ViT-B/32", "output_contract": "score->bool"},
    "video_aesthetics_filter": {"target_model": "video-aesthetic-v1", "output_contract": "score->bool"},
    "video_captioning_from_vlm_mapper": {"target_model": "VLM-caption-v1", "output_contract": "text"},
}


def is_mock_gpu_op(dj_ops: str) -> bool:
    return dj_ops in MOCK_OP_MODELS


SEED_RULE = "sha256(mock_version|dj_ops|input_id)"
INPUT_ID_RULE = "local path under the data root -> data-root-relative path; bytes -> sha256 of content; other values unchanged"


def _data_root_prefix() -> str | None:
    """数据根（与 paths.de_bench_root 同源）。按当前 VOLC_DE_BENCH_ROOT 取值缓存，避免逐行解析。"""
    env = os.environ.get("VOLC_DE_BENCH_ROOT", "")
    return _data_root_for(env)


@functools.lru_cache(maxsize=8)
def _data_root_for(_env: str) -> str | None:
    try:
        from paths import de_bench_root
        return str(de_bench_root().resolve())
    except Exception:
        return None


def mock_input_id(value: object) -> str:
    """Mock 内容的输入 ID：与机器无关。

    数据根下的本地路径 → 相对数据根的路径（两台机器数据根不同也得到同一 ID）；
    bytes（原生 download 产出的图像内容）→ 内容 sha256；其余值原样转字符串。
    """
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "sha256:" + hashlib.sha256(bytes(value)).hexdigest()
    s = "" if value is None else str(value)
    if "://" in s or not os.path.isabs(s):
        return s
    root = _data_root_prefix()
    if root:
        norm = os.path.normpath(s)
        if norm == root or norm.startswith(root + os.sep):
            return os.path.relpath(norm, root)
    return s


def _seed(input_id: str, op: str = "") -> int:
    """确定性 seed = sha256(mock_version | [dj_ops |] input_id);同输入+同版本+同算子 → 同结果,跨平台一致。

    op 为空时保持旧算法(兼容);各 mock 算子传自己的 dj_ops,使不同算子的分数互相独立。
    """
    key = f"{MOCK_VERSION}|{op}|{input_id}" if op else f"{MOCK_VERSION}|{input_id}"
    return int(hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:16], 16)


def mock_result_meta(dj_ops: str, input_id: str) -> dict:
    """每条 mock 结果的 provenance(结果标识;报告必须带,不得简称"模型已跑通")。"""
    m = MOCK_OP_MODELS.get(dj_ops, {})
    return {"implementation": "mock", "mock_version": MOCK_VERSION, "seed": _seed(mock_input_id(input_id), dj_ops),
            "target_model": m.get("target_model", "unknown"), "latency_ms": 0, "latency_mode": "zero"}


def mock_score(input_id: str, op: str = "") -> float:
    """确定性 [0,1) 分数(input_id + 版本 [+ 算子] seed);0ms,不 sleep。"""
    return (_seed(input_id, op) % 10_000) / 10_000.0


def mock_vector(input_id: str, dim: int) -> list[float]:
    """确定性单位归一 float 向量(与真实 embedding 同类型/维度/归一口径);内容 = seed 展开,非随机。"""
    if int(dim) <= 0:
        raise ValueError(f"mock_vector dim 须 >0: {dim}")
    vals = []
    for i in range(int(dim)):
        h = hashlib.sha256(f"{MOCK_VERSION}|{input_id}|{i}".encode("utf-8", errors="ignore")).hexdigest()[:8]
        vals.append((int(h, 16) % 20001 - 10000) / 10000.0)   # [-1,1)
    norm = math.sqrt(sum(v * v for v in vals)) or 1.0
    return [v / norm for v in vals]                            # 归一(与真实句向量归一一致)


def mock_caption(input_id: str) -> str:
    """确定性 mock 字幕(明确带 mock 版本标识,不冒充真实 VLM 输出)。"""
    return f"mock_caption[{MOCK_VERSION}] {input_id}"


def _emitted_output(dj_ops: str, params: dict) -> tuple[str, bool]:
    """按本次步骤参数推出 mock 算子实际产出的类型，并判断是否符合登记的输出合同。

    构建器按 params 决定分支（emit_vector 才走向量分支），所以这里与实际产出一致；
    不能只抄登记表，否则合同不符时运行标识也会显示"符合"。
    """
    if dj_ops == "image_clip_vectorize_mapper":
        if params.get("emit_vector"):
            return f"fixed_size_list<float>[{int(params.get('dim', 16))}]", True
        return "string placeholder (image_embedding_stub:<name>:dim=N)", False
    if dj_ops in ("image_aesthetics_filter", "image_text_similarity_filter", "video_aesthetics_filter"):
        return "score->bool", True
    if dj_ops == "video_captioning_from_vlm_mapper":
        return "text", True
    return "unknown", False


def mock_manifest(steps) -> dict:
    """给定一条 pipeline 的步骤（task.pipeline 的 dict，或只给 dj_ops 名），声明其中 GPU/NPU **mock 替身**的
    run 级 provenance。

    报告/manifest 据此标注:哪些算子是 mock(非真实推理)、目标模型、输出合同、实际产出、时延模式。
    这是"每条结果可查 provenance"在 run 级的落点(逐行 seed 由 mock_result_meta 按 seed_rule 推导,
    不入 manifest 以免膨胀)。**无 mock 环节 → has_mock=False**(core/PDF 纯真实链此字段即为空,不误标)。
    """
    ops = []
    for step in steps or []:
        if isinstance(step, dict):
            dj = str(step.get("dj_ops") or "")
            params = step.get("params") or {}
        else:
            dj, params = str(step), {}
        m = MOCK_OP_MODELS.get(dj)
        if m is None:
            continue
        emitted, ok = _emitted_output(dj, params)
        ops.append({
            "dj_ops": dj,
            "implementation": "mock",
            "mock_version": MOCK_VERSION,
            "target_model": m["target_model"],
            "output_contract": m["output_contract"],
            "emitted_output": emitted,
            "contract_ok": ok,
            "latency_mode": "zero",
        })
    return {
        "has_mock": bool(ops),
        "mock_version": MOCK_VERSION if ops else None,
        "seed_rule": SEED_RULE if ops else None,
        "input_id_rule": INPUT_ID_RULE if ops else None,
        "contract_ok": all(o["contract_ok"] for o in ops),
        "note": "mock 仅验数据工程链路,不代表真实 GPU/NPU 推理性能;报告不得简称'模型已跑通'。",
        "ops": ops,
    }
