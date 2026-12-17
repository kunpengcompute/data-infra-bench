"""Describe row/data differences between two result JSONs; do not require equality."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runner.output_observation import compare_observations


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path)
    ap.add_argument("right", type=Path)
    ap.add_argument("--id-field")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    def read(path):
        value = json.loads(path.read_text())
        value = value.get("metrics", value)
        if value.get("output_observation") is not None:
            return value["output_observation"]
        if "rows" in value:
            return value
        if "output_rows" in value:
            return {"rows": value["output_rows"], "statistics_scope": "rows_only", "columns": {}, "samples": []}
        raise ValueError(f"No output row observation in {path}")
    result = compare_observations(read(args.left), read(args.right), id_field=args.id_field)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
