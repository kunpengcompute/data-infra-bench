"""D2 校验单测：find_stub_ops 检出 stub 算子；未登记 loud fail；check 脚本 --help 冒烟。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from runner.op_source_policy import find_stub_ops, is_stub_op

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stub_ops_detected():
    # core 全收口后，仍是 stub 的是 GPU 算子(gpu_deferred,engine_best,非 core)
    stubs = find_stub_ops(["clean_html_mapper", "image_aesthetics_filter", "bge_vectorize_mapper",
                           "perplexity_filter", "pdf_ocr_mapper"])
    assert "image_aesthetics_filter" in stubs    # GPU stub(非 core)
    assert "bge_vectorize_mapper" not in stubs   # D2：真 sentence-transformers
    assert "perplexity_filter" not in stubs      # D2：真 KenLM
    assert "pdf_ocr_mapper" not in stubs         # D2：真 tesseract OCR(已收口)
    assert "clean_html_mapper" not in stubs       # native


def test_bge_vectorize_cleared_from_stub():
    assert is_stub_op("bge_vectorize_mapper") is False  # D2 回归守卫：别再被标回 stub


def test_non_stub_native_udf_pass():
    assert is_stub_op("clean_html_mapper") is False       # native
    assert is_stub_op("sentence_split_mapper") is False    # udf(nltk)，非 stub


def test_unknown_op_loud_fails():
    with pytest.raises(KeyError):
        find_stub_ops(["totally_made_up_op"])


def test_dedup_preserves_order():
    stubs = find_stub_ops(["image_aesthetics_filter", "image_aesthetics_filter", "clean_html_mapper"])
    assert stubs == ["image_aesthetics_filter"]


def test_check_script_help():
    r = subprocess.run([sys.executable, "scripts/validation/check_op_sources.py", "--help"],
                       cwd=_REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "stub" in (r.stdout + r.stderr).lower()
