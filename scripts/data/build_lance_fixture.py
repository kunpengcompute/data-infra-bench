#!/usr/bin/env python3
"""
生成固定 Benchmark 数据集：Lance + JSONL 镜像 + manifest。

设计要点：
- daft_ray 读 Lance；datajuicer_native 读 JSONL —— 内容由同一 samples 列表循环生成，保证一致
- rows 与 samples 来自 task JSON；可用 --rows / --dataset-id 覆盖

用法::

    python scripts/data/build_lance_fixture.py \\
        --task tasks/pipeline_text_fineweb_minhash_lsh_v1.json

输出（相对 $DE_BENCH/fixtures/）::

    {fixture_id}.lance/
    {fixture_id}.jsonl
    {fixture_id}.manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SIM_ROOT = Path(__file__).resolve().parents[2]
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from paths import fixtures_dir, resolve_sim_path  # noqa: E402


def _load_task(task_path: Path) -> dict:
    with open(task_path, encoding="utf-8") as f:
        return json.load(f)


def _cycle_samples(samples: list[str], rows: int) -> list[str]:
    """samples[i % len(samples)] —— 与 Demo 文档中 fixture 生成规则一致。"""
    return [samples[i % len(samples)] for i in range(rows)]


def _write_jsonl(path: Path, field: str, texts: list[str]) -> None:
    """每行一个 JSON 对象，供 Data-Juicer dataset_path 读取。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({field: t}, ensure_ascii=False) + "\n")


def _write_lance(path: Path, field: str, texts: list[str]) -> None:
    """通过 Daft 写入 Lance 目录（覆盖已有 dataset）。"""
    import daft

    df = daft.from_pydict({field: texts})
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        import shutil

        shutil.rmtree(path)
    df.write_lance(str(path), mode="overwrite")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Lance + JSONL benchmark fixture")
    ap.add_argument("--task", required=True, help="Task JSON path")
    ap.add_argument("--dataset-id", default=None, help="Override fixture base name")
    ap.add_argument("--rows", type=int, default=None, help="Override row count")
    args = ap.parse_args()

    task_path = resolve_sim_path(args.task)
    task = _load_task(task_path)
    inp = task["input"]
    if inp.get("kind") not in ("synthetic_text", "lance"):
        raise SystemExit("task.input.kind must be synthetic_text or lance (with rows/samples)")

    field = inp.get("field", "text")
    rows = args.rows or int(inp.get("rows", 0))
    samples = inp.get("samples") or []
    if rows <= 0 or not samples:
        raise SystemExit("Need positive rows and non-empty samples in task JSON")

    dataset_id = args.dataset_id or inp.get("fixture_id") or "text_fineweb_edu_s0"
    fix_dir = fixtures_dir()
    lance_path = fix_dir / f"{dataset_id}.lance"
    jsonl_path = fix_dir / f"{dataset_id}.jsonl"
    manifest_path = fix_dir / f"{dataset_id}.manifest.json"

    texts = _cycle_samples(samples, rows)
    print(f"[fixture] rows={rows} field={field} -> {fix_dir}", flush=True)

    _write_jsonl(jsonl_path, field, texts)
    print(f"[fixture] wrote JSONL {jsonl_path}", flush=True)

    _write_lance(lance_path, field, texts)
    print(f"[fixture] wrote Lance {lance_path}", flush=True)

    # manifest 供 input_loader 补全 rows / jsonl_path / samples
    manifest = {
        "dataset_id": dataset_id,
        "task_id": task.get("task_id"),
        "rows": rows,
        "field": field,
        "lance_path": str(lance_path),
        "jsonl_path": str(jsonl_path),
        "samples_count": len(samples),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[fixture] wrote manifest {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
