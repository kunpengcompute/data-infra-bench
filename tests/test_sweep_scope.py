"""sweep_cpu_budget.sh 默认集合(rep/all)的引擎归属回归。

设计裁定 2026-07-22 裁定：`text_corpus_minhash_dedup` 定为 **Daft-only**，DJ 实现只作显式语义
诊断，不进入默认 sweep。这里用脚本的 `SWEEP_LIST_ONLY` 可测接缝断言：
1. MinHash 在 rep/all 默认集里都只有 daft_ray（不带 datajuicer_native）；
2. 其它有 DJ 公平 baseline 的条目(fineweb/laion)仍保留 datajuicer_native（只精准剥 MinHash）；
3. 显式自定义 SWEEP_TASKS 仍能带 datajuicer_native（保留显式诊断能力）。

纯脚本行为，不需要 daft/真实 fixtures：用 stub python 作 DAFT_PY、临时目录作数据根。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SWEEP = _REPO / "scripts" / "bench" / "sweep_cpu_budget.sh"


def _list_specs(sweep_tasks: str) -> dict[str, set[str]]:
    """跑 SWEEP_LIST_ONLY，返回 {task: {engines}}。"""
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        env.update(
            DAFT_PY=sys.executable,          # stub：跳过 xarch 解析
            VOLC_DE_BENCH_ROOT=tmp,
            SWEEP_TASKS=sweep_tasks,
            SWEEP_LIST_ONLY="1",
        )
        out = subprocess.run(
            ["bash", str(_SWEEP)], env=env, capture_output=True, text=True, timeout=60,
        )
    assert out.returncode == 0, f"list-only 退出非零:\n{out.stderr}\n{out.stdout}"
    specs: dict[str, set[str]] = {}
    for line in out.stdout.splitlines():
        line = line.strip()
        if ":" not in line or line.startswith("[") or " " in line.split(":", 1)[0]:
            continue  # 跳过 [sweep] 日志行，只留 task:engines
        task, engines = line.split(":", 1)
        specs[task] = {e.strip() for e in engines.split(",") if e.strip()}
    return specs


def test_minhash_is_daft_only_in_rep():
    specs = _list_specs("rep")
    assert "text_corpus_minhash_dedup" in specs
    assert specs["text_corpus_minhash_dedup"] == {"daft_ray"}, specs["text_corpus_minhash_dedup"]


def test_minhash_is_daft_only_in_all():
    specs = _list_specs("all")
    assert specs["text_corpus_minhash_dedup"] == {"daft_ray"}, specs["text_corpus_minhash_dedup"]


def test_all_keeps_dj_baseline_for_non_divergent():
    # 只精准剥 MinHash：fineweb/laion 仍是两引擎对比，不受影响。
    specs = _list_specs("all")
    assert "datajuicer_native" in specs["pipeline_text_fineweb_full_min"]
    assert "datajuicer_native" in specs["image_laion_clean_canonical"]


def test_explicit_custom_scope_still_allows_dj_for_minhash():
    # 保留显式诊断能力：手动指定 MinHash+DJ 仍能跑（不被默认口径拦掉）。
    specs = _list_specs("text_corpus_minhash_dedup:daft_ray,datajuicer_native")
    assert specs["text_corpus_minhash_dedup"] == {"daft_ray", "datajuicer_native"}
