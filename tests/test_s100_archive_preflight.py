"""Read-only preflight's contract, using an in-memory miniature nuScenes tier."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from scripts.data.preflight_nusc_s100_archive import (
    CAMERAS,
    REQUIRED,
    archive_index,
    preflight,
    safe_relative_name,
)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, bytes]]:
    root = tmp_path / "nusc"
    meta = root / "v1.0-trainval"
    name, scene_token, sample_token = "scene-0001", "scene-token", "sample-token"
    _write_json(meta / "scene.json", [{"name": name, "token": scene_token}])
    _write_json(meta / "sample.json", [{"token": sample_token, "scene_token": scene_token}])
    sensors, calibrated, sample_data, blobs = [], [], [], {}
    for channel in REQUIRED:
        sensor_token, calibrated_token = f"sensor-{channel}", f"cal-{channel}"
        sensors.append({"token": sensor_token, "channel": channel,
                        "modality": "camera" if channel in CAMERAS else "lidar"})
        calibrated.append({"token": calibrated_token, "sensor_token": sensor_token})
        path = f"samples/{channel}/key.jpg"
        sample_data.append({"sample_token": sample_token, "calibrated_sensor_token": calibrated_token,
                            "is_key_frame": True, "filename": path})
        blobs[path] = channel.encode()
    for channel in CAMERAS:
        path = f"sweeps/{channel}/next.jpg"
        sample_data.append({"sample_token": sample_token, "calibrated_sensor_token": f"cal-{channel}",
                            "is_key_frame": False, "filename": path})
        blobs[path] = channel.encode() + b"sweep"
    _write_json(meta / "sensor.json", sensors)
    _write_json(meta / "calibrated_sensor.json", calibrated)
    _write_json(meta / "sample_data.json", sample_data)
    scope = tmp_path / "scope.json"
    _write_json(scope, {"datasets": {"v1.0-trainval": {"tiers": {"s100": {
        "scene_names": [name], "n_scenes": 1,
        "names_sha256": hashlib.sha256(name.encode()).hexdigest(),
    }}}}})
    archive = tmp_path / "03.tgz"
    return archive, root, scope, blobs


def _archive(path: Path, blobs: dict[str, bytes], extra: tuple[str, bytes, bytes] | None = None) -> None:
    with tarfile.open(path, "w:gz") as out:
        for name, data in blobs.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            out.addfile(member, io.BytesIO(data))
        if extra:
            name, data, kind = extra
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(data) if kind == tarfile.REGTYPE else 0
            out.addfile(member, io.BytesIO(data) if kind == tarfile.REGTYPE else None)


def test_complete_archive_is_ready_without_extracting(tmp_path):
    archive, root, scope, blobs = _fixture(tmp_path)
    _archive(archive, blobs)
    expected = hashlib.sha256(archive.read_bytes()).hexdigest()
    result = preflight(archive, root, scope, "s100", expected)
    assert result["status"] == "READY_FOR_REVIEW"
    assert result["keyframe_files"] == 12
    assert result["camera_sweep_files"] == 6
    assert result["required_files"] == len(result["missing_available_in_archive"]) == 18
    assert result["missing_not_in_archive"] == []
    assert not (root / "samples").exists()  # preflight never extracts


def test_existing_file_is_not_counted_for_extraction(tmp_path):
    archive, root, scope, blobs = _fixture(tmp_path)
    _archive(archive, blobs)
    path = root / "samples" / CAMERAS[0] / "key.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(blobs[f"samples/{CAMERAS[0]}/key.jpg"])
    result = preflight(archive, root, scope, "s100", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert result["existing_files_count"] == 1
    assert len(result["missing_available_in_archive"]) == 17


def test_unknown_archive_prefix_is_not_guessed(tmp_path):
    archive, root, scope, blobs = _fixture(tmp_path)
    _archive(archive, {f"unknown-prefix/{path}": data for path, data in blobs.items()})
    result = preflight(archive, root, scope, "s100", hashlib.sha256(archive.read_bytes()).hexdigest())
    assert result["status"] == "NOT_READY"
    assert len(result["missing_not_in_archive"]) == 18


def test_untrusted_sha_is_not_ready(tmp_path):
    archive, root, scope, blobs = _fixture(tmp_path)
    _archive(archive, blobs)
    assert "trusted_archive_sha256_not_supplied" in preflight(archive, root, scope, "s100")["reasons"]
    assert "archive_sha256_mismatch" in preflight(archive, root, scope, "s100", "0" * 64)["reasons"]


def test_archive_traversal_and_link_are_unsafe(tmp_path):
    archive, _, _, _ = _fixture(tmp_path)
    _archive(archive, {}, ("../escape", b"bad", tarfile.REGTYPE))
    _, unsafe, _ = archive_index(archive)
    assert unsafe and "../escape" in unsafe[0]
    _archive(archive, {}, ("samples/link", b"", tarfile.SYMTYPE))
    _, unsafe, _ = archive_index(archive)
    assert unsafe and "unsupported tar member type" in unsafe[0]


def test_normalized_duplicate_is_unsafe(tmp_path):
    archive, _, _, _ = _fixture(tmp_path)
    _archive(archive, {"samples/a": b"a"}, ("./samples/a", b"b", tarfile.REGTYPE))
    _, unsafe, _ = archive_index(archive)
    assert unsafe and "duplicate normalized tar member" in unsafe[0]


def test_metadata_traversal_is_rejected():
    for name in ("../escape", "/root/escape", "C:/escape", "samples\\escape"):
        try:
            safe_relative_name(name)
        except ValueError:
            continue
        raise AssertionError(f"unsafe path accepted: {name}")


def test_cli_reports_json_and_exit_code(tmp_path):
    archive, root, scope, blobs = _fixture(tmp_path)
    _archive(archive, blobs)
    command = [sys.executable, str(Path(__file__).resolve().parents[1] /
                                "scripts/data/preflight_nusc_s100_archive.py"),
               "--archive", str(archive), "--nusc-root", str(root),
               "--scope-config", str(scope), "--tier", "s100",
               "--expected-sha256", hashlib.sha256(archive.read_bytes()).hexdigest()]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "READY_FOR_REVIEW"
    command[-1] = "0" * 64
    rejected = subprocess.run(command, check=False, capture_output=True, text=True)
    assert rejected.returncode == 2
    assert json.loads(rejected.stdout)["status"] == "NOT_READY"
