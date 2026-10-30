"""P-4 AD 反扩展诊断插桩回归（设计裁定 2026-07-22 步骤1）。

验证 _load_nusc_index 在 VOLC_AD_DIAG 门控下，每次真加载追加一行结构化诊断
（pid/进程内加载序号/耗时/条目数/RSS 增量），用于在 benchmark 主机上按 into_partitions
统计"加载次数是否随 worker 数增长"。纯 Python，可 .venv 跑。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ops import ad_ops


def _write_min_nusc(root: Path) -> None:
    (root / "sample_data.json").write_text(json.dumps([
        {"filename": "samples/CAM_FRONT/x.jpg", "sample_token": "s1",
         "calibrated_sensor_token": "c1", "ego_pose_token": "e1",
         "timestamp": 100, "fileformat": "jpg"}]))
    (root / "calibrated_sensor.json").write_text(json.dumps([{"token": "c1", "sensor_token": "sen1"}]))
    (root / "sensor.json").write_text(json.dumps([{"token": "sen1", "channel": "CAM_FRONT", "modality": "camera"}]))
    (root / "ego_pose.json").write_text(json.dumps([{"token": "e1", "translation": [0, 0, 0], "timestamp": 100}]))


def test_diag_writes_one_line_per_load_when_enabled(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "nusc_a"          # 唯一路径 → 避开 lru_cache 命中
        root.mkdir()
        _write_min_nusc(root)
        diag = Path(d) / "diag.jsonl"
        monkeypatch.setenv("VOLC_AD_DIAG", "1")
        monkeypatch.setenv("VOLC_AD_DIAG_FILE", str(diag))
        idx = ad_ops._load_nusc_index(str(root))
        assert "x.jpg" in idx
        lines = diag.read_text().strip().splitlines()
        assert len(lines) == 1, f"应恰好 1 行诊断，实际 {len(lines)}"
        rec = json.loads(lines[0])
        assert rec["pid"] == os.getpid()
        assert rec["n_entries"] == 1
        assert rec["load_seq_in_proc"] >= 1
        for k in ("t_load_s", "rss_before_mb", "rss_after_mb", "rss_delta_mb"):
            assert k in rec


def test_diag_silent_when_disabled(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "nusc_b"
        root.mkdir()
        _write_min_nusc(root)
        diag = Path(d) / "diag.jsonl"
        monkeypatch.delenv("VOLC_AD_DIAG", raising=False)
        monkeypatch.setenv("VOLC_AD_DIAG_FILE", str(diag))
        ad_ops._load_nusc_index(str(root))
        assert not diag.exists(), "未开门控不应写诊断文件"
