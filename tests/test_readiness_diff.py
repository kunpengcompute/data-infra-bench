"""readiness_diff:从 readiness JSON 抽数据集摘要 + 两机 diff 标对齐。纯函数 dev 真跑。"""
from __future__ import annotations

import json

from scripts.validation import readiness_diff as rd


def test_find_datasets_and_arch(tmp_path):
    doc = {"arch": "aarch64", "rows": [
        {"dataset": "FineWeb-Edu", "files": 14, "gb": 28.52, "status": "ok"},
        {"dataset": "LibriSpeech", "files": 1, "gb": 0.35, "status": "ok"},
    ]}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    s = rd.summary(str(p))
    assert "aarch64\tFineWeb-Edu\t14" in s
    assert "aarch64\tLibriSpeech\t1" in s


def test_diff_flags_misaligned():
    lines = [
        "ARM\tFineWeb-Edu\t14\t28.52",
        "x86\tFineWeb-Edu\t14\t28.52",
        "ARM\tLibriSpeech\t1\t0.35",
        "x86\tLibriSpeech\t2\t23.4",
    ]
    out = rd.diff(lines)
    # FineWeb 两机 14 → 对齐;LibriSpeech 1 vs 2 → 不对齐
    assert "FineWeb-Edu" in out and "LibriSpeech" in out
    assert "不对齐 1 个" in out
    # 对齐行应有 ✅,不齐行 ❌
    fineweb_line = [l for l in out.splitlines() if "FineWeb-Edu" in l][0]
    libri_line = [l for l in out.splitlines() if "LibriSpeech" in l][0]
    assert "✅" in fineweb_line
    assert "❌" in libri_line


def test_diff_all_aligned():
    out = rd.diff(["ARM\tA\t5\t1.0", "x86\tA\t5\t1.0"])
    assert "全部对齐" in out
