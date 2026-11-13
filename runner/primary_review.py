"""Validate the selected-workload inventory without changing formal defaults."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = {"text", "video", "image", "audio", "pdf", "ads", "vector"}


def validate_inventory(value: dict, root: Path = ROOT) -> list[str]:
    errors = []
    if value.get("schema_version") != 1:
        errors.append("unsupported schema_version")
    rows = value.get("pipelines", [])
    ids = [r.get("id") for r in rows]
    if len(ids) != 7 or set(ids) != IDS:
        errors.append("exactly seven distinct selected pipelines required")
    cases = [r.get("case_id") for r in rows]
    if len(set(cases)) != 7 or any(not isinstance(case, str) or not case.startswith("BM-") for case in cases):
        errors.append("seven distinct business case IDs required")
    for row in rows:
        label = row.get("id", "unknown")
        for key in ("task", "entry"):
            path = Path(row.get(key, ""))
            if path.is_absolute() or ".." in path.parts or not path.parts or not (root / path).is_file():
                errors.append(f"{label}: invalid {key} path")
        for key in ("name", "current_fixture", "target_dataset", "default_implementation", "candidate", "timing"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                errors.append(f"{label}: missing {key}")
        for key in ("target_connected", "migration_changes_workload"):
            if type(row.get(key)) is not bool:
                errors.append(f"{label}: {key} must be boolean")
        for key in ("verified", "unverified"):
            if not isinstance(row.get(key), list) or not all(isinstance(s, str) and s for s in row[key]):
                errors.append(f"{label}: invalid {key}")
    ads = next((r for r in rows if r.get("id") == "ads"), {})
    if ads.get("task") != "tasks/pipeline_ad_video.json" or ads.get("entry") != "scripts/pipelines/run_ad_video.py":
        errors.append("AD must use its single parent entry, not an ingest/dataloader component")
    return errors


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "configs/pipelines/primary_review.json")
    args = parser.parse_args()
    value = json.loads(args.inventory.read_text(encoding="utf-8"))
    errors = validate_inventory(value)
    print(json.dumps({"ok": not errors, "errors": errors}, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
