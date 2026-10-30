#!/usr/bin/env python3
"""
Build a real text benchmark dataset from downloaded parquet or JSON Lines shards.

Supported inputs: ``*.parquet`` (e.g. FineWeb-Edu) and line-delimited JSON
``*.jsonl`` / ``*.json`` / ``*.jsonl.gz`` / ``*.json.gz`` (e.g. C4).

The output mirrors scripts/data/build_lance_fixture.py:
  - {dataset_id}.lance/ for daft_ray
  - {dataset_id}.jsonl for datajuicer_native
  - {dataset_id}.manifest.json as the single metadata authority

Examples:
  export HF_ENDPOINT=https://hf-mirror.com
  python3 scripts/data/hf_snapshot_download.py HuggingFaceFW/fineweb-edu --repo-type dataset \
    --include "sample/10BT/000_00000.parquet" --local-dir "$VOLC_DE_BENCH_ROOT/raw/fineweb_edu"
  python3 scripts/data/build_real_text_dataset.py \
    --source "$VOLC_DE_BENCH_ROOT/raw/fineweb_edu/sample/10BT" \
    --dataset-id text_fineweb_edu_s0 --rows 1000 --task-id text_fineweb_edu_pipeline@v0

  python3 scripts/data/hf_snapshot_download.py allenai/c4 --repo-type dataset \
    --include "en/c4-train.00000-of-01024.json.gz" --local-dir "$VOLC_DE_BENCH_ROOT/raw/c4"
  python3 scripts/data/build_real_text_dataset.py \
    --source "$VOLC_DE_BENCH_ROOT/raw/c4/en" --dataset-id text_corpus_s0 --rows 100000
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq

_SIM_ROOT = Path(__file__).resolve().parents[2]
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from paths import fixtures_dir  # noqa: E402


TEXT_COLUMN_CANDIDATES = ("text", "content", "raw_content", "document")


JSONL_SUFFIXES = (".jsonl", ".json", ".jsonl.gz", ".json.gz")
DEFAULT_PATTERNS = ("**/*.parquet",) + tuple(f"**/*{s}" for s in JSONL_SUFFIXES)


def _is_jsonl(path: Path) -> bool:
    return path.name.endswith(JSONL_SUFFIXES)


def _iter_source_files(source: Path, pattern: str | None) -> list[Path]:
    """--pattern 未给时：目录下有 parquet 就只取 parquet，否则取 JSON Lines；两者不混用。"""
    if source.is_file():
        return [source]
    patterns = [pattern] if pattern else list(DEFAULT_PATTERNS)
    found = {Path(p) for pat in patterns for p in glob.glob(str(source / pat), recursive=True)}
    files = sorted(p for p in found if p.is_file())
    if pattern is None:
        parquet = [p for p in files if p.suffix == ".parquet"]
        files = parquet or [p for p in files if _is_jsonl(p)]
    return files


def _choose_text_column(schema_names: list[str], explicit: str | None) -> str:
    if explicit:
        if explicit not in schema_names:
            raise SystemExit(f"text column '{explicit}' not in source schema: {schema_names}")
        return explicit
    for name in TEXT_COLUMN_CANDIDATES:
        if name in schema_names:
            return name
    raise SystemExit(
        "Could not infer text column. "
        f"Tried {TEXT_COLUMN_CANDIDATES}; schema has {schema_names}. "
        "Pass --text-column explicitly."
    )


def _iter_values(path: Path, text_column: str | None, state: dict) -> Iterable[object]:
    if _is_jsonl(path):
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if state.get("column") is None:
                    state["column"] = _choose_text_column(list(record), text_column)
                yield record.get(state["column"])
        return
    pf = pq.ParquetFile(path)
    if state.get("column") is None:
        state["column"] = _choose_text_column(pf.schema_arrow.names, text_column)
    for batch in pf.iter_batches(columns=[state["column"]], batch_size=4096):
        yield from batch.column(0).to_pylist()


def _iter_texts(files: list[Path], text_column: str | None, limit: int) -> Iterable[str]:
    remaining = limit
    state: dict = {}
    for path in files:
        for value in _iter_values(path, text_column, state):
            if value is None:
                continue
            text = str(value)
            if not text:
                continue
            yield text
            remaining -= 1
            if remaining <= 0:
                return


def _write_jsonl(path: Path, field: str, texts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for text in texts:
            f.write(json.dumps({field: text}, ensure_ascii=False) + "\n")


def _write_lance(path: Path, field: str, texts: list[str]) -> None:
    try:
        import daft
    except ImportError as exc:
        raise SystemExit(
            "daft is required to write Lance. Activate the cross-arch env, "
            "or rerun with --jsonl-only to validate extraction only."
        ) from exc

    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    daft.from_pydict({field: texts}).write_lance(str(path), mode="overwrite")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Lance + JSONL from real text parquet / JSON Lines shards")
    ap.add_argument("--source", required=True, help="Parquet / JSON Lines file or directory")
    ap.add_argument("--pattern", default=None,
                    help="Glob under --source when it is a directory (default: parquet, else JSON Lines)")
    ap.add_argument("--dataset-id", required=True, help="Fixture base name under $DE_BENCH/fixtures")
    ap.add_argument("--rows", type=int, default=1000, help="Maximum non-empty rows to extract")
    ap.add_argument("--field", default="text", help="Output JSON/Lance field name")
    ap.add_argument("--text-column", default=None, help="Source text column / JSON key; inferred by default")
    ap.add_argument("--task-id", default=None, help="Task id recorded in manifest")
    ap.add_argument("--jsonl-only", action="store_true", help="Skip Lance writing; useful outside xarch env")
    args = ap.parse_args()

    source = Path(args.source).expanduser().resolve()
    files = _iter_source_files(source, args.pattern)
    if not files:
        raise SystemExit(f"No parquet / JSON Lines files found under {source} (pattern={args.pattern!r})")
    if args.rows <= 0:
        raise SystemExit("--rows must be positive")

    texts = list(_iter_texts(files, args.text_column, args.rows))
    if not texts:
        raise SystemExit("No non-empty text rows extracted")

    fix_dir = fixtures_dir()
    lance_path = fix_dir / f"{args.dataset_id}.lance"
    jsonl_path = fix_dir / f"{args.dataset_id}.jsonl"
    manifest_path = fix_dir / f"{args.dataset_id}.manifest.json"

    print(f"[real-text] source_files={len(files)} rows={len(texts)} field={args.field}")
    _write_jsonl(jsonl_path, args.field, texts)
    print(f"[real-text] wrote JSONL {jsonl_path}")

    if not args.jsonl_only:
        _write_lance(lance_path, args.field, texts)
        print(f"[real-text] wrote Lance {lance_path}")

    manifest = {
        "dataset_id": args.dataset_id,
        "task_id": args.task_id,
        "rows": len(texts),
        "field": args.field,
        "source": str(source),
        "source_files": [str(p) for p in files],
        "lance_path": str(lance_path),
        "jsonl_path": str(jsonl_path),
        "builder": "scripts/data/build_real_text_dataset.py",
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[real-text] wrote manifest {manifest_path}")


if __name__ == "__main__":
    main()
