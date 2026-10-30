"""Minimal spec-completion operators for pipeline smoke validation.

These operators are intentionally lightweight. They make every spec pipeline
executable on tiny fixtures when GPU models, PDF toolchains, or AD datasets are
not available. They are for correctness/smoke coverage only, not performance
or semantic-equivalence claims.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Callable


def _stable_score(value: str, *, modulo: int = 1000) -> float:
    h = hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()
    return (int(h[:8], 16) % modulo) / float(modulo)


def dj_perplexity_ok(
    text: str,
    *,
    max_ppl: float = 1_000_000.0,
    min_len: int = 1,
    **_: object,
) -> bool:
    """Fake perplexity filter: deterministic text quality gate.

    The real spec needs a KenLM/model-backed perplexity score. For smoke tests,
    keep non-empty text and avoid introducing a model dependency.
    """
    if text is None:
        return False
    return len(str(text).strip()) >= int(min_len) and float(max_ppl) >= 0


def dj_download_file(path_or_url: str, *, output_dir: str | None = None, **_: object) -> str:
    """Materialize a URL or pass through an existing local file path."""
    if not path_or_url:
        return path_or_url
    if os.path.exists(path_or_url):
        return path_or_url
    out_root = Path(output_dir or os.environ.get("VOLC_DE_BENCH_DOWNLOAD_DIR", "/tmp/volc_bench_downloads"))
    out_root.mkdir(parents=True, exist_ok=True)
    name = Path(path_or_url.split("?", 1)[0]).name or "downloaded_file"
    dst = out_root / name
    if dst.exists():
        return str(dst)
    if path_or_url.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(path_or_url, timeout=30) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            return str(dst)
        except Exception:
            return path_or_url
    return path_or_url


# GPU/NPU mock(Mock 规范 §三.2):确定性内容(input+seed+mock 版本)+ 0ms;provenance 见
# ops.mock_provenance.mock_result_meta。engine_best 专用,不冒充真实推理,报告不得简称"已跑通"。
def dj_video_aesthetics_ok(path: str, *, min_score: float = 0.0, **_: object) -> bool:
    from ops.mock_provenance import mock_score
    return mock_score(path) >= float(min_score)


def dj_video_caption(path: str, **_: object) -> str:
    from ops.mock_provenance import mock_caption
    return mock_caption(path)


def dj_image_aesthetics_ok(path: str, *, min_score: float = 0.0, **_: object) -> bool:
    from ops.mock_provenance import mock_score
    return mock_score(path) >= float(min_score)


def dj_image_text_similarity_ok(path: str, *, min_score: float = 0.0, **_: object) -> bool:
    from ops.mock_provenance import mock_score
    return mock_score(path) >= float(min_score)


def dj_image_clip_vectorize(path: str, *, dim: int = 16, **_: object) -> str:
    return f"image_embedding_stub:{Path(path).name}:dim={int(dim)}"


def dj_bge_vectorize(text: str, *, dim: int = 16, **_: object) -> str:
    digest = hashlib.sha256(str(text).encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"bge_embedding_stub:{digest}:dim={int(dim)}"


def dj_pdf_parse(path: str, **_: object) -> str:
    try:
        data = Path(path).read_bytes()
    except Exception:
        return f"pdf_parse_stub:{path}"
    text = data[:4096].decode("utf-8", errors="ignore").replace("\x00", " ")
    text = " ".join(text.split())
    return text or f"pdf_parse_stub:{Path(path).name}"


def dj_pdf_ocr(text: str, **_: object) -> str:
    return str(text) + " ocr_stub"


def dj_pdf_table_extract(text: str, **_: object) -> str:
    return str(text) + " table_stub"


def dj_ad_sensor_align(path: str, **_: object) -> str:
    return f"{path} ad_aligned_stub"


def dj_ad_index(path: str, **_: object) -> str:
    return f"{path} ad_index_stub"


MapperFn = Callable[[str], str]
FilterFn = Callable[[str], bool]

SPEC_STUB_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "download_file_mapper": dj_download_file,
    "video_captioning_from_vlm_mapper": dj_video_caption,
    "image_clip_vectorize_mapper": dj_image_clip_vectorize,
    "bge_vectorize_mapper": dj_bge_vectorize,
    "pdf_parse_mapper": dj_pdf_parse,
    "pdf_ocr_mapper": dj_pdf_ocr,
    "pdf_table_extract_mapper": dj_pdf_table_extract,
    "ad_sensor_align_mapper": dj_ad_sensor_align,
    "ad_index_mapper": dj_ad_index,
}

SPEC_STUB_FILTER_REGISTRY: dict[str, FilterFn] = {
    "perplexity_filter": dj_perplexity_ok,
    "video_aesthetics_filter": dj_video_aesthetics_ok,
    "image_aesthetics_filter": dj_image_aesthetics_ok,
    "image_text_similarity_filter": dj_image_text_similarity_ok,
}
