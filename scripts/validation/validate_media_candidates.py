#!/usr/bin/env python3
"""Tiny real-media candidate CLI closure; local execution only, never a performance run."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def validate(out: Path) -> dict:
    import lance
    import pyarrow as pa
    import jsonschema
    from ops.audio_ops import _find_ffmpeg

    files = [ROOT / f for f in ("runner/media_e2e_candidate.py", "runner/video_source_candidate.py",
        "scripts/pipelines/run_two_layer_audio.py", "scripts/pipelines/run_two_layer_video_segments.py",
        "tasks/audio_asr_prep_canonical.json", "tasks/video_scene_split_etl.json",
        "ops/audio_ops.py", "ops/video_ops.py", "scripts/validation/validate_media_candidates.py")]
    before = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    out.mkdir(parents=True, exist_ok=False)
    ffmpeg = _find_ffmpeg()
    for name, duration in (("tone", 1.2), ("short", 0.1)):
        subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                        f"sine=frequency=440:sample_rate=16000:duration={duration}",
                        "-threads", "1", str(out / f"{name}.wav")], check=True, capture_output=True)
    video = out / "scenes.mp4"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:size=32x32:rate=10:duration=4.8", "-f", "lavfi", "-i",
                    "color=c=white:size=32x32:rate=10:duration=1.2", "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                    "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-threads", "1", str(video)],
                   check=True, capture_output=True)
    schema = json.loads((ROOT / "schemas/media_candidate_result.schema.json").read_text())
    results = {}
    for modality in ("audio", "video"):
        for mixed in (False, True):
            label = f"{modality}_{'mixed' if mixed else 'good'}"
            root = out / label
            root.mkdir()
            rows = [{"object_id": "good", "file_path": str(out / "tone.wav" if modality == "audio" else video)}]
            if mixed:
                if modality == "audio":
                    rows.append({"object_id": "short", "file_path": str(out / "short.wav")})
                rows.append({"object_id": "missing", "file_path": str(out / "missing.media")})
            objects = root / "objects.lance"
            lance.write_dataset(pa.Table.from_pylist(rows), str(objects), mode="create")
            target, metrics = root / "segments.lance", root / "metrics.json"
            if modality == "audio":
                command = [sys.executable, "scripts/pipelines/run_two_layer_audio.py", "--task",
                           "tasks/audio_asr_prep_canonical.json", "--skip-dj", "--seg-dir", str(root / "artifacts"),
                           "--candidate-mode", "observed-v1"]
            else:
                command = [sys.executable, "scripts/pipelines/run_two_layer_video_segments.py", "--task",
                           "tasks/video_scene_split_etl.json", "--candidate-mode", "source-v1",
                           "--candidate-duration-filter-scope", "segment"]
            command += ["--candidate-executor", "local", "--objects-lance", str(objects),
                        "--segments-out", str(target), "--json-out", str(metrics)]
            proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            (root / "command.json").write_text(json.dumps(command, indent=2))
            (root / "stdout.log").write_text(proc.stdout)
            (root / "stderr.log").write_text(proc.stderr)
            assert proc.returncode == (1 if mixed else 0), (label, proc.returncode, proc.stderr)
            result = json.loads(metrics.read_text())
            jsonschema.validate(result, schema)
            assert result["executor"] == "local" and result["formal"] is False
            assert result["object_count_conserved"] and result["object_counts"]["ok"] == 1
            assert result["object_counts"]["failed"] == int(mixed)
            assert result["object_counts"]["filtered"] == int(mixed and modality == "audio")
            assert result["timing_s"]["worker_stages"]["extra_probe"] > 0
            stored = lance.dataset(str(target)).to_table()
            assert stored.num_rows == result["segments"]
            assert set(stored["original_source_id"].to_pylist()) == {"good"}
            good = next(r for r in result["results"] if r["source_id"] == "good")
            if modality == "audio":
                assert len(good["trace"]) == 6
                assert result["segments"] == 2
                assert "unknown_after_time_changing_filter" in good["source_mapping"]
                assert all(r["original_start_ms"] is None for r in good["segments"])
                assert [r["start_ms"] for r in good["segments"]] == [0, 1000]
                assert any(t.get("observation", {}).get("implementation", "").endswith("not_nmf_snr") for t in good["trace"])
            else:
                assert result["segments"] == result["frames"] == 3
                assert result["frame_failures"] == 0
                frame_table = lance.dataset(result["frames_uri"]).to_table()
                assert frame_table.num_rows == 3 and set(frame_table["original_source_id"].to_pylist()) == {"good"}
                assert good["source_mapping"] == "original_and_processed_frame_clocks_equal"
                scenes = next(t["physical_scene_files"] for t in good["trace"] if t["op"] == "video_split_by_scene_mapper")
                assert len(scenes) == 2 and all(Path(p).is_file() for p in scenes)
                assert [r["source_start_ms"] for r in good["segments"]] == [0, 4000, 4800]
                assert all(frame["original_source_id"] == "good" for frame in good["frames"])
            if mixed:
                failed = next(r for r in result["results"] if r["source_id"] == "missing")
                assert failed["errors"] and failed["original_source_path"].endswith("missing.media")
            results[label] = {"returncode": proc.returncode, "object_counts": result["object_counts"],
                              "segments": result["segments"], "frames": result["frames"], "metrics": str(metrics)}
    assert before == {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, "source edited during validation"
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    summary = {"ok": True, "repo_head": head, "source_sha256": before,
               "executor": "local", "performance": False, "cases": results,
               "scope": "actual old entry points with opt-in candidates on synthetic tiny media; target datasets not claimed"}
    (out / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    result = validate(parser.parse_args().out)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
