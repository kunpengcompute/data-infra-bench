"""回归围栏（L1）：锁死同源口径的金标值 + 保护文本 lance 链路不被媒体分支改动波及。

为什么要金标：canonical/segmentation 契约是 Daft 与 DJ、ARM 与 x86 判"同源"的唯一锚。
任何对 fingerprint/rollup/plan 口径的**无意改动**（后续迁移最容易踩）都会被这些
硬编码 hex 抓到——它们必须与 build_file_manifest_dataset / check_media_parity 及两机
历史产出保持逐字节一致，改动此文件需同步说明为何口径变更。
"""
from __future__ import annotations

import json

import pytest

from runner import canonical_contract as cc
from runner import segmentation_contract as sc

# 固定金标向量（勿改；改了下面 hex 也要改，且必须解释口径变更原因）
_ROWS = [
    {"sample_id": "a", "rel_path": "m/a.jpg", "sha256": "a" * 64, "bytes": 100},
    {"sample_id": "b", "rel_path": "m/b.jpg", "sha256": "b" * 64, "bytes": 200},
]
_OBJS = [
    {"object_id": "v1", "duration_ms": 5000},
    {"object_id": "v2", "duration_ms": 3000},
]
_SPEC = {"strategy": "uniform_fps", "fps": 1.0}


def test_content_fingerprint_golden():
    assert cc.content_fingerprint(_ROWS) == \
        "db18f89c5601ec3dd272e46f8e8dbb2ca325a7654d05032eabd8ceb1f6daf7d6"


def test_checksum_rollup_golden():
    # 必须与 build_file_manifest_dataset.py / check_media_parity.py 的无分隔符 rollup 一致
    assert cc.checksum_rollup(_ROWS) == \
        "fa0dafbf43f1f551e536353e9d1a942a8e86e41a0b58dfeaf264ef217f6b862a"


def test_segment_plan_fingerprint_golden():
    assert sc.segment_plan_fingerprint(_OBJS, _SPEC) == \
        "c5aa2b8e333ff37eab10e272387149ef2700cd0c00b9ee49ee80a3e80a0ecae4"


def test_spec_fingerprint_golden():
    assert sc.spec_fingerprint(_SPEC) == \
        "621cae57eeeabfe95317612a08eb17365a89cd539284eb818446bf9cbcad6171"


# ---- 文本 lance 链路回归：modality 缺省 → 媒体分支全惰性，不污染 16/16 绿文本链 ----

def test_text_lance_path_inert_to_media_branches(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    from runner.input_loader import resolve_task_input

    lance_dir = tmp_path / "fixtures" / "text_web.lance"
    lance_dir.mkdir(parents=True)  # 仅需路径存在；无 lance 时 count_rows 走 except

    task = {"input": {"kind": "lance", "field": "text",
                      "path": "fixtures/text_web.lance"}}
    ri = resolve_task_input(task)

    assert ri["kind"] == "lance" and ri["field"] == "text"
    # 无 modality → 所有 canonical-media 附加信息必须惰性为空
    assert ri["modality"] is None
    assert ri["mirror_meta"] is None
    assert ri["input_fingerprint"] is None
    assert ri["checksum_rollup"] is None
    # path_keys 只含 field，不得注入 image_path/audio_path/video_path
    assert ri["path_keys"] == ["text"]
    assert not any(k in ri["path_keys"] for k in ("image_path", "audio_path", "video_path"))
