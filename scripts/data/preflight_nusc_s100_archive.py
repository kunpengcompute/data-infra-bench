#!/usr/bin/env python3
"""Read-only s100 archive preflight. Never extracts, freezes, or changes files.

The expected paths are derived from the committed scene tier and the original
nuScenes metadata JSON, using the same selection rules as the hardcase sensor
freeze and video encoder. This is a planning check, not a replacement for the
later per-file SHA freeze and golden gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tarfile
from pathlib import Path

GIB = 1024 ** 3
CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_RIGHT", "CAM_BACK_LEFT",
)
REQUIRED = (*CAMERAS, "LIDAR_TOP", "RADAR_FRONT", "RADAR_FRONT_LEFT",
            "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_name(name: str) -> str:
    """Accept only an unambiguous POSIX path beneath the intended root."""
    if not name or name.startswith("/") or "\\" in name or "\x00" in name or re.match(r"^[A-Za-z]:", name):
        raise ValueError(f"unsafe archive/metadata path: {name!r}")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"unsafe archive/metadata path: {name!r}")
    return "/".join(parts)


def archive_index(archive: Path) -> tuple[dict[str, int], list[str], int]:
    """Read the tar metadata only. The archive is never extracted."""
    files: dict[str, int] = {}
    unsafe: list[str] = []
    members = 0
    with tarfile.open(archive, mode="r:*") as source:
        for member in source:
            members += 1
            try:
                if member.isdir() and member.name in (".", "./"):
                    continue
                name = safe_relative_name(member.name)
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsupported tar member type: {member.name!r}")
                if member.isfile():
                    if name in files:
                        raise ValueError(f"duplicate normalized tar member: {name!r}")
                    files[name] = member.size
            except ValueError as exc:
                unsafe.append(str(exc))
    return files, unsafe, members


def _json(root: Path, version: str, name: str) -> list[dict]:
    with (root / version / f"{name}.json").open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, list):
        raise ValueError(f"{name}.json is not an array")
    return value


def scoped_files(root: Path, scope_config: Path, tier: str, version: str = "v1.0-trainval") -> dict:
    """Select the 12 keyframe channels and all non-key camera sweeps."""
    cfg = json.loads(scope_config.read_text(encoding="utf-8"))
    if not re.fullmatch(r"v1\.0-(trainval|mini)", version):
        raise ValueError(f"unsupported metadata version: {version!r}")
    spec = cfg["datasets"][version]["tiers"][tier]
    names = list(spec["scene_names"])
    name_sha = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if len(names) != spec["n_scenes"] or len(set(names)) != len(names) or name_sha != spec["names_sha256"]:
        raise ValueError("scene tier names/count/SHA mismatch")
    scene = {r["name"]: r["token"] for r in _json(root, version, "scene")}
    missing_scenes = sorted(set(names) - scene.keys())
    if missing_scenes:
        raise ValueError(f"tier scenes missing from metadata: {missing_scenes[:10]}")
    scene_tokens = {scene[name] for name in names}
    sample_tokens = {r["token"] for r in _json(root, version, "sample") if r["scene_token"] in scene_tokens}
    sensors = {r["token"]: (r["channel"], r["modality"]) for r in _json(root, version, "sensor")}
    calibrated = {r["token"]: sensors[r["sensor_token"]] for r in _json(root, version, "calibrated_sensor")}

    keyframes: dict[str, str] = {}
    sweeps: dict[str, str] = {}
    counts: dict[tuple[str, str], int] = {}
    for row in _json(root, version, "sample_data"):
        sample_token = row["sample_token"]
        if sample_token not in sample_tokens:
            continue
        channel, modality = calibrated[row["calibrated_sensor_token"]]
        path = safe_relative_name(row["filename"])
        if row["is_key_frame"] and channel in REQUIRED:
            counts[(sample_token, channel)] = counts.get((sample_token, channel), 0) + 1
            keyframes.setdefault(path, channel)  # first source JSON row wins
        elif not row["is_key_frame"] and modality == "camera":
            sweeps.setdefault(path, channel)
    bad = [(sample, channel, counts.get((sample, channel), 0))
           for sample in sorted(sample_tokens) for channel in REQUIRED
           if counts.get((sample, channel), 0) != 1]
    if bad:
        raise ValueError(f"keyframe metadata incomplete/duplicated: {len(bad)} sample-channel pairs; {bad[:5]}")
    overlaps = set(keyframes) & set(sweeps)
    if overlaps:
        raise ValueError(f"keyframe/sweep filename overlap: {sorted(overlaps)[:5]}")
    return {
        "scene_count": len(names), "scene_names_sha256": name_sha,
        "sample_count": len(sample_tokens), "keyframe_files": keyframes,
        "camera_sweep_files": sweeps,
    }


def preflight(archive: Path, root: Path, scope_config: Path, tier: str,
              expected_sha256: str | None = None, version: str = "v1.0-trainval") -> dict:
    if not archive.is_absolute() or not root.is_absolute() or not scope_config.is_absolute():
        raise ValueError("archive, nusc-root and scope-config must be absolute paths")
    if not archive.is_file() or not root.is_dir() or not scope_config.is_file():
        raise ValueError("archive, nusc-root or scope-config does not exist")
    expected = expected_sha256.lower() if expected_sha256 else None
    if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected SHA-256 must be 64 hex digits")

    scoped = scoped_files(root, scope_config, tier, version)
    files, unsafe, n_members = archive_index(archive)
    actual_sha = sha256_file(archive)
    required = {**scoped["keyframe_files"], **scoped["camera_sweep_files"]}
    existing_count, missing, can_restore, absent = 0, [], [], []
    existing_bytes = restore_bytes = 0
    root_real = root.resolve()
    escaped_existing = []
    for path in sorted(required):
        local = root / path
        if not local.resolve().is_relative_to(root_real):
            escaped_existing.append(path)
            missing.append(path)
            absent.append(path)
            continue
        if local.is_file():
            existing_count += 1
            existing_bytes += local.stat().st_size
        else:
            missing.append(path)
            if path in files:
                can_restore.append(path)
                restore_bytes += files[path]
            else:
                absent.append(path)
    free = shutil.disk_usage(root).free
    # Conservative planning budget from the handoff, not a measured s100 size.
    package_reserve = 40 * GIB
    margin = 20 * GIB
    required_free = restore_bytes + package_reserve + margin
    reasons = []
    if unsafe:
        reasons.append("unsafe_or_ambiguous_archive_members")
    if escaped_existing:
        reasons.append("existing_path_escapes_nusc_root")
    if absent:
        reasons.append("missing_files_not_at_archive_root_layout")
    if expected is None:
        reasons.append("trusted_archive_sha256_not_supplied")
    elif actual_sha != expected:
        reasons.append("archive_sha256_mismatch")
    if free < required_free:
        reasons.append("insufficient_planning_space")
    return {
        "status": "READY_FOR_REVIEW" if not reasons else "NOT_READY",
        "reasons": reasons,
        "archive": {"path": str(archive), "bytes": archive.stat().st_size,
                    "sha256": actual_sha, "expected_sha256": expected,
                    "sha256_matches": actual_sha == expected if expected else None,
                    "members": n_members, "regular_files": len(files),
                    "unsafe_members": unsafe},
        "nusc_root": str(root), "scope_config": str(scope_config), "tier": tier,
        "metadata_version": version,
        "scene_count": scoped["scene_count"], "scene_names_sha256": scoped["scene_names_sha256"],
        "sample_count": scoped["sample_count"],
        "keyframe_files": len(scoped["keyframe_files"]),
        "camera_sweep_files": len(scoped["camera_sweep_files"]),
        "required_files": len(required), "existing_files_count": existing_count,
        "missing_files": missing, "missing_available_in_archive": can_restore,
        "missing_not_in_archive": absent, "existing_paths_escaping_root": escaped_existing,
        "space": {"filesystem_free_bytes": free, "existing_selected_bytes": existing_bytes,
                  "selected_extraction_bytes": restore_bytes,
                  "estimated_distribution_package_reserve_bytes": package_reserve,
                  "planning_margin_bytes": margin,
                  "planning_required_free_bytes": required_free,
                  "planning_only": True},
        "notes": [
            "No files were extracted, frozen, or changed.",
            "Existing files were counted by size only; the later freeze must hash them.",
            "Archive members match only exact samples/ or sweeps/ relative paths; unknown prefixes are not guessed.",
            "READY_FOR_REVIEW is not authorization to extract and is not a formal data freeze.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--nusc-root", required=True, type=Path)
    ap.add_argument("--scope-config", type=Path,
                    default=Path(__file__).resolve().parents[2] / "configs" / "ad_hardcase_scene_tiers.json")
    ap.add_argument("--tier", default="s100")
    ap.add_argument("--metadata-version", default="v1.0-trainval",
                    choices=("v1.0-trainval", "v1.0-mini"))
    ap.add_argument("--expected-sha256", default=None)
    args = ap.parse_args()
    try:
        result = preflight(args.archive, args.nusc_root, args.scope_config, args.tier,
                           args.expected_sha256, args.metadata_version)
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        result = {"status": "NOT_READY", "reasons": [f"{type(exc).__name__}: {exc}"],
                  "archive": str(args.archive), "nusc_root": str(args.nusc_root)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "READY_FOR_REVIEW" else 2


if __name__ == "__main__":
    raise SystemExit(main())
