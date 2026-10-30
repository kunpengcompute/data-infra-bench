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

import hashlib
import math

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


def _seed(input_id: str) -> int:
    """确定性 seed = sha256(mock_version | input_id);同输入+同版本 → 同结果,跨平台一致。"""
    return int(hashlib.sha256(f"{MOCK_VERSION}|{input_id}".encode("utf-8", errors="ignore")).hexdigest()[:16], 16)


def mock_result_meta(dj_ops: str, input_id: str) -> dict:
    """每条 mock 结果的 provenance(结果标识;报告必须带,不得简称"模型已跑通")。"""
    m = MOCK_OP_MODELS.get(dj_ops, {})
    return {"implementation": "mock", "mock_version": MOCK_VERSION, "seed": _seed(input_id),
            "target_model": m.get("target_model", "unknown"), "latency_ms": 0, "latency_mode": "zero"}


def mock_score(input_id: str) -> float:
    """确定性 [0,1) 分数(input_id + 版本 seed);0ms,不 sleep。"""
    return (_seed(input_id) % 10_000) / 10_000.0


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


def mock_manifest(dj_ops_list) -> dict:
    """给定一条 pipeline 的执行算子名序列,声明其中 GPU/NPU **mock 替身**的 run 级 provenance。

    报告/manifest 据此标注:哪些算子是 mock(非真实推理)、目标模型、输出合同、时延模式。
    这是"每条结果可查 provenance"在 run 级的落点(逐行 seed 由 mock_result_meta 保证,不入 manifest
    以免膨胀)。**无 mock 环节 → has_mock=False**(core/PDF 纯真实链此字段即为空,不误标)。
    """
    ops = []
    for dj in dj_ops_list or []:
        m = MOCK_OP_MODELS.get(str(dj))
        if m is None:
            continue
        ops.append({
            "dj_ops": str(dj),
            "implementation": "mock",
            "mock_version": MOCK_VERSION,
            "target_model": m["target_model"],
            "output_contract": m["output_contract"],
            "latency_mode": "zero",
        })
    return {
        "has_mock": bool(ops),
        "mock_version": MOCK_VERSION if ops else None,
        "note": "mock 仅验数据工程链路,不代表真实 GPU/NPU 推理性能;报告不得简称'模型已跑通'。",
        "ops": ops,
    }
