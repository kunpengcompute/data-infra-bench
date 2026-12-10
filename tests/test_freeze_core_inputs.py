"""P5-A 批量 Core 输入冻结：路径解析必须来自 task，不得维护另一份手工表。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from scripts.validation.freeze_core_inputs import resolve_core_inputs


def _task(root: Path, pipeline: str, input_cfg: dict) -> None:
    (root / "tasks").mkdir(parents=True, exist_ok=True)
    (root / "tasks" / f"{pipeline}.json").write_text(json.dumps({"input": input_cfg}))


def test_resolve_core_inputs_uses_lance_and_manifest_task_fields(tmp_path):
    data_root = tmp_path / "data"
    (data_root / "fixtures" / "text.lance").mkdir(parents=True)
    manifest = data_root / "fixtures" / "media" / "video.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"file_path":"video.mp4"}\n')
    task_root = tmp_path / "repo" / "tasks"
    _task(task_root.parent, "text", {"kind": "lance", "path": "fixtures/text.lance"})
    _task(task_root.parent, "video", {"kind": "file_manifest", "manifest_path": "fixtures/media/video.jsonl"})

    resolved, errors = resolve_core_inputs(
        {"core_business": ["text", "video"]}, task_root=task_root, data_root=data_root
    )

    assert errors == []
    assert resolved == [
        {"pipeline": "text", "kind": "lance", "input_path": str(data_root / "fixtures/text.lance")},
        {"pipeline": "video", "kind": "file_manifest", "input_path": str(manifest)},
    ]


def test_resolve_core_inputs_fails_before_write_for_missing_or_unknown_input(tmp_path):
    task_root = tmp_path / "repo" / "tasks"
    _task(task_root.parent, "missing", {"kind": "lance", "path": "fixtures/missing.lance"})
    _task(task_root.parent, "unknown", {"kind": "jsonl", "path": "fixtures/in.jsonl"})

    resolved, errors = resolve_core_inputs(
        {"core_business": ["missing", "unknown"]}, task_root=task_root, data_root=tmp_path / "data"
    )

    assert resolved == []
    assert any("输入不存在" in error for error in errors)
    assert any("受支持的 input.kind" in error for error in errors)


def test_cli_writes_a_compatible_sidecar_for_one_core_input(tmp_path):
    data_root = tmp_path / "data"
    input_path = data_root / "fixtures" / "primary7" / "text_fineweb_edu.lance"
    input_path.mkdir(parents=True)
    (input_path / "part-0.bin").write_bytes(b"fixture")
    out_dir = tmp_path / "sidecars"
    script = Path(__file__).parents[1] / "scripts" / "validation" / "freeze_core_inputs.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(data_root),
            "--pipeline",
            "pipeline_text_fineweb_minhash_lsh_v1",
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    sidecar = json.loads(
        (out_dir / "pipeline_text_fineweb_minhash_lsh_v1.scale.freeze.json").read_text()
    )
    assert sidecar["pipeline"] == "pipeline_text_fineweb_minhash_lsh_v1"
    assert sidecar["threshold_status"] == "TBD"
    assert sidecar["input_path"] == str(input_path)
    assert sidecar["perf_unblocked"] is False
