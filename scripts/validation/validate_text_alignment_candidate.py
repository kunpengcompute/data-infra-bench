#!/usr/bin/env python3
"""Run the complete clean/dedup/chunk candidate against direct DJ objects, offline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def validate(out: Path) -> dict:
    from ops.text_alignment_candidate import text_dep_versions

    task_path = ROOT / "tasks/text_dj_alignment_candidate.json"
    files = [task_path, ROOT / "ops/text_alignment_candidate.py", ROOT / "runner/text_alignment_candidate.py", Path(__file__)]
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    task = json.loads(task_path.read_text())
    versions = text_dep_versions(step["dj_ops"] for step in task["pipeline"])
    from data_juicer.ops.base_op import OPERATORS
    from data_juicer.utils.constant import HashKeys
    import lance

    out.mkdir(parents=True, exist_ok=False)
    text = "<p>alpha a@example.com</p>\n" + ("a long paragraph with several words. " * 24)
    rows = [{"source_doc_id": "first", "text": text}, {"source_doc_id": "duplicate", "text": text},
            {"source_doc_id": "lines", "text": "first line\nsecond line"},
            {"source_doc_id": "empty", "text": ""}]
    source = out / "input.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    expected, seen = [], set()
    operations = [(step["dj_ops"], OPERATORS.modules[step["dj_ops"]](**step.get("params", {})))
                  for step in task["pipeline"]]
    for row in rows:
        value = row["text"]
        for name, op in operations:
            if name == "document_deduplicator":
                key = op.compute_hash({op.text_key: value})[HashKeys.hash]
                if key in seen:
                    break
                seen.add(key)
            elif name == "text_chunk_mapper":
                chunks = op.process_batched({op.text_key: [value]})[op.text_key]
                expected.extend({"source_doc_id": row["source_doc_id"], "chunk_index": i, "text": chunk}
                                for i, chunk in enumerate(chunks))
            else:
                value = op.process_batched({op.text_key: [value]})[op.text_key][0]
    assert len([r for r in expected if r["source_doc_id"] == "first"]) > 1
    assert not any(r["source_doc_id"] == "duplicate" for r in expected)
    assert any("\n" in r["text"] for r in expected if r["source_doc_id"] == "lines")
    modes = {}
    for mode in ("udf", "native"):
        target = out / f"{mode}.lance"
        command = [sys.executable, "-m", "runner.text_alignment_candidate", "--task", str(task_path),
                   "--input", str(source), "--out", str(target), "--executor", "local"]
        if mode == "native":
            command.append("--native-expressions")
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (out / f"{mode}.stdout.log").write_text(proc.stdout)
        (out / f"{mode}.stderr.log").write_text(proc.stderr)
        assert proc.returncode == 0, proc.stderr
        actual = lance.dataset(str(target)).to_table().to_pylist()
        assert actual == expected, (mode, actual, expected)
        modes[mode] = {"returncode": proc.returncode, "rows_equal_direct_dj": True,
                       "metrics": json.loads(target.with_suffix(".metrics.json").read_text())}
    assert before == {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "source edited during validation"
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    result = {"ok": True, "repo_head": head, "source_sha256": before,
              "input_documents": len(rows), "expected_chunks": len(expected),
              "duplicate_documents_removed": 1, "internal_newline_preserved": True,
              "versions": {**versions, "py-data-juicer": importlib.metadata.version("py-data-juicer"),
                           "wcwidth": importlib.metadata.version("wcwidth")},
              "python": sys.executable, "modes": modes,
              "scope": "complete delivered clean/dedup/chunk task; no TXT-02 MinHash or model quality filters"}
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = validate(args.out)
    print(json.dumps({k: v for k, v in result.items() if k != "modes"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
