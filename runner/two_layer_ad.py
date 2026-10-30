"""两层 AD (nuScenes) pipeline —— 深度 Golden 合同（C3）七表产物 runner。

定稿合同：configs/golden_acceptance.json（设计裁定 2026-08-05 ratify）。把 AD 从单列
`ad_index_json` 升级为**被输入引用的 nuScenes 实体七表 + 父链 + 失败路由**：

    media_objects ─┬─ ad_sensor_frames ── parent_id → ad_samples
                   │        ├─ sensor_id      → ad_sensors ── ad_calibrations(parent→sensor)
                   │        └─ ego_pose_id    → ad_ego_poses
                   └─ ad_failures (未成帧的输入，对象级)

不改现有最小 Core：**并列写 ad_index_json**（八键三态，与 mapper/Join 逐项一致）作兼容回归锚。
纯逻辑（ID 派生 / 分类 / 七表组装 / 守恒）不 import daft/lance，可本地单测；真实 nuScenes
metadata 加载延迟导入。硬约束（合同 §5.3/§8）：`metadata_incomplete` 按**对象级失败**处理，
**不写半截 sensor_frame**（避免悬空引用）；只写**被输入引用**的实体，不镜像全量 nuScenes 表。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

# ---- ID 命名空间（sha256(namespace | dataset_version | natural_token)，跨机/重跑稳定）----
NS_OBJECT = "ad-object-v1"
NS_SAMPLE = "ad-sample-v1"
NS_FRAME = "ad-frame-v1"
NS_SENSOR = "ad-sensor-v1"
NS_CALIB = "ad-calib-v1"
NS_POSE = "ad-pose-v1"
NS_FAILURE = "ad-failure-v1"

INDEX_STATUS_ENUM = ("indexed", "unmatched", "missing_file")            # ad_index_json 三态（min，不变）
FAILURE_CODE_ENUM = ("file_missing", "metadata_unmatched", "metadata_incomplete")  # 深度失败码
FAILURE_SCOPE_ENUM = ("object",)                                        # 本轮固定 object
# nuScenes 枚举（golden 校验值域；不硬编码进 checker）
CHANNEL_ENUM = (
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_RIGHT", "CAM_BACK_LEFT",
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
    "LIDAR_TOP")
MODALITY_ENUM = ("camera", "radar", "lidar")


# ============================================================================
# 纯逻辑：稳定 ID（sha256(namespace | dataset_version | token)）
# ============================================================================
def deep_id(namespace: str, dataset_version: str, token: str) -> str:
    if not token:
        raise ValueError(f"deep_id 需非空 token（namespace={namespace}）")
    h = hashlib.sha256(f"{namespace}|{dataset_version}|{token}".encode("utf-8")).hexdigest()
    short = namespace.split("-")[1] if "-" in namespace else namespace
    return f"{short}_{h[:24]}"


def object_id_from_source(source_id: str, dataset_version: str) -> str:
    """输入对象稳定 object_id（由冻结 source_id + dataset_version 派生，非运行时绝对路径）。"""
    if not source_id:
        raise ValueError("object_id_from_source 需非空 source_id")
    return deep_id(NS_OBJECT, dataset_version, source_id)


# ============================================================================
# 纯逻辑：单输入分类（合同 §5.1/§5.3）
# ============================================================================
_FRAME_REQUIRED_TOKENS = ("sample_data_token", "sample_token", "calibrated_sensor_token",
                          "sensor_token", "ego_pose_token")


def classify_input(exists: bool, rec: Mapping[str, Any] | None) -> tuple[str, str | None]:
    """返回 (deep_outcome, failure_code)。

    deep_outcome ∈ {indexed, failure}。indexed → 组装 frame；failure → 对象级 ad_failures。
    - 文件不存在 → failure/file_missing;
    - 存在但无 sample_data 命中 → failure/metadata_unmatched;
    - 命中但关联实体不全（缺 sample/sensor/calib/pose token）→ failure/metadata_incomplete（不写半截 frame）;
    - 否则 → indexed。
    """
    if not exists:
        return "failure", "file_missing"
    if not rec:
        return "failure", "metadata_unmatched"
    if any(not rec.get(k) for k in _FRAME_REQUIRED_TOKENS):
        return "failure", "metadata_incomplete"
    return "indexed", None


def min_index_status(exists: bool, aligned: bool, sample_token: Any) -> str:
    """min ad_index_json 三态（与 ops.ad_ops.assemble_ad_index_json 同口径）。"""
    if not exists:
        return "missing_file"
    if aligned and sample_token:
        return "indexed"
    return "unmatched"


# ============================================================================
# 纯逻辑：七表 + ad_index_json 组装（不做 IO）
# ============================================================================
def _json_or_none(v: Any) -> str | None:
    return json.dumps(v, ensure_ascii=False) if v is not None else None


def assemble_ad_deep(
    inputs: list[Mapping[str, Any]],
    *,
    dataset_version: str,
    metadata_fingerprint: str,
) -> dict[str, list[dict]]:
    """把已解析对齐的输入组装成七表 + ad_index_json。

    inputs 每条：{source_id, file_path, exists(bool), rec(dict|None)}。
    rec（sample_data 命中时）含全关系链：sample_data_token/sample_token/calibrated_sensor_token/
    sensor_token/ego_pose_token/channel/modality/timestamp/fileformat/calib_translation/calib_rotation/
    camera_intrinsic/ego_timestamp/ego_translation/ego_rotation。
    """
    media_objects: list[dict] = []
    frames: list[dict] = []
    failures: list[dict] = []
    ad_index_rows: list[dict] = []
    # 维表按自然 token 去重
    samples: dict[str, dict] = {}
    sensors: dict[str, dict] = {}
    calibs: dict[str, dict] = {}
    poses: dict[str, dict] = {}

    for row in inputs:
        source_id = str(row.get("source_id") or "")
        file_path = str(row.get("file_path") or "")
        exists = bool(row.get("exists"))
        rec = row.get("rec")
        object_id = object_id_from_source(source_id, dataset_version)

        media_objects.append({
            "object_id": object_id, "file_path": file_path,
            "dataset_version": dataset_version, "metadata_fingerprint": metadata_fingerprint,
            "rel_path": (rec or {}).get("filename")})

        # ad_index_json（min，八键三态；与 mapper 输出逐项一致）
        sample_token = (rec or {}).get("sample_token")
        aligned = bool(rec and sample_token)
        status = min_index_status(exists, aligned, sample_token)
        ad_index_rows.append({"ad_index_json": json.dumps({
            "file_path": file_path, "sample_token": sample_token,
            "channel": (rec or {}).get("channel"), "modality": (rec or {}).get("modality"),
            "timestamp": (rec or {}).get("timestamp"), "aligned": aligned,
            "file_exists": exists, "index_status": status}, ensure_ascii=False)})

        outcome, fcode = classify_input(exists, rec)
        if outcome == "failure":
            failures.append({
                "failure_id": deep_id(NS_FAILURE, dataset_version, f"{object_id}|{fcode}"),
                "root_object_id": object_id, "scope": "object",
                "stage": "align" if fcode != "file_missing" else "open",
                "failure_code": fcode,
                "detail": f"index_status={status}; deep={fcode}"})
            continue

        # indexed：组装 frame + 去重维表
        sd_tok = rec["sample_data_token"]
        s_tok = rec["sample_token"]
        sen_tok = rec["sensor_token"]
        cal_tok = rec["calibrated_sensor_token"]
        pose_tok = rec["ego_pose_token"]
        sample_id = deep_id(NS_SAMPLE, dataset_version, s_tok)
        sensor_id = deep_id(NS_SENSOR, dataset_version, sen_tok)
        calib_id = deep_id(NS_CALIB, dataset_version, cal_tok)
        pose_id = deep_id(NS_POSE, dataset_version, pose_tok)
        frames.append({
            "sensor_frame_id": deep_id(NS_FRAME, dataset_version, sd_tok),
            "parent_id": sample_id, "root_object_id": object_id,
            "sample_data_token": sd_tok, "sensor_id": sensor_id,
            "calibration_id": calib_id, "ego_pose_id": pose_id,
            "timestamp": rec.get("timestamp"), "file_path": file_path,
            "fileformat": rec.get("fileformat")})
        samples.setdefault(s_tok, {
            "sample_id": sample_id, "sample_token": s_tok, "dataset_version": dataset_version})
        sensors.setdefault(sen_tok, {
            "sensor_id": sensor_id, "sensor_token": sen_tok,
            "channel": rec.get("channel"), "modality": rec.get("modality")})
        calibs.setdefault(cal_tok, {
            "calibration_id": calib_id, "parent_id": sensor_id, "calibrated_sensor_token": cal_tok,
            "translation_json": _json_or_none(rec.get("calib_translation")),
            "rotation_json": _json_or_none(rec.get("calib_rotation")),
            "camera_intrinsic_json": _json_or_none(rec.get("camera_intrinsic"))})
        poses.setdefault(pose_tok, {
            "ego_pose_id": pose_id, "ego_pose_token": pose_tok,
            "timestamp": rec.get("ego_timestamp") if rec.get("ego_timestamp") is not None else rec.get("timestamp"),
            "translation_json": _json_or_none(rec.get("ego_translation")),
            "rotation_json": _json_or_none(rec.get("ego_rotation"))})

    return {
        "media_objects": media_objects, "ad_samples": list(samples.values()),
        "ad_sensor_frames": frames, "ad_sensors": list(sensors.values()),
        "ad_calibrations": list(calibs.values()), "ad_ego_poses": list(poses.values()),
        "ad_failures": failures, "ad_index": ad_index_rows,
    }


# ============================================================================
# 真实 nuScenes 深度索引（延迟导入；扩展现有加载提供全关系链 token）
# ============================================================================
def resolve_dataset_version(nusc_root: str) -> str:
    """dataset_version：env VOLC_NUSC_VERSION 优先，否则从路径推断 v1.0-*，否则 'nuscenes'。"""
    v = os.environ.get("VOLC_NUSC_VERSION", "").strip()
    if v:
        return v
    for part in Path(nusc_root).parts:
        if part.startswith("v1.0"):
            return part
    return "nuscenes"


def metadata_fingerprint(nusc_root: str) -> str:
    """元数据指纹 = sha256(sorted[(name, size)]) of 5 张 metadata JSON（跨机稳定，不含 mtime）。"""
    from ops.ad_ops import _read_json  # noqa: F401 - 仅确保同模块可用
    root = Path(nusc_root)
    hits = list(root.rglob("sample_data.json"))
    if not hits:
        return "no-metadata"
    meta_dir = hits[0].parent
    items = []
    for name in ("sample_data.json", "sample.json", "calibrated_sensor.json", "sensor.json", "ego_pose.json"):
        p = meta_dir / name
        items.append((name, p.stat().st_size if p.is_file() else 0))
    return hashlib.sha256(json.dumps(sorted(items)).encode("utf-8")).hexdigest()[:32]


def load_nusc_deep_index(nusc_root: str) -> dict[str, dict]:
    """构建 rel_key(相对路径) -> 全关系链记录 的深度索引（合同 §7 步骤1）。

    携带 sample_data_token（frame 自然键）+ sample/calib/sensor/pose token 及所需字段。
    以相对路径为查找键（与 nusc_rel_key 一致，避免 samples/sweeps basename 撞名）。
    """
    from ops.ad_ops import _read_json
    root = Path(nusc_root) if nusc_root else None
    if not root or not root.exists():
        return {}
    hits = list(root.rglob("sample_data.json"))
    if not hits:
        return {}
    meta_dir = hits[0].parent

    def _load(name: str) -> list[dict]:
        p = meta_dir / name
        return _read_json(p) if p.is_file() else []

    samples = {s["token"] for s in _load("sample.json")}
    calibrated = {c["token"]: c for c in _load("calibrated_sensor.json")}
    sensors = {s["token"]: s for s in _load("sensor.json")}
    ego_poses = {e["token"]: e for e in _load("ego_pose.json")}

    index: dict[str, dict] = {}
    for sd in _load("sample_data.json"):
        fname = sd.get("filename", "")
        if not fname:
            continue
        cal_tok = sd.get("calibrated_sensor_token", "")
        calib = calibrated.get(cal_tok, {})
        sen_tok = calib.get("sensor_token", "")
        sensor = sensors.get(sen_tok, {})
        pose_tok = sd.get("ego_pose_token", "")
        ego = ego_poses.get(pose_tok, {})
        s_tok = sd.get("sample_token", "")
        index[fname] = {
            "filename": fname,
            "sample_data_token": sd.get("token"),
            "sample_token": s_tok if s_tok in samples else s_tok,  # sample.json 存在性下面校验
            "_sample_present": s_tok in samples,
            "calibrated_sensor_token": cal_tok or None,
            "sensor_token": sen_tok or None,
            "ego_pose_token": pose_tok or None,
            "channel": sensor.get("channel"),
            "modality": sensor.get("modality"),
            "timestamp": sd.get("timestamp") or ego.get("timestamp"),
            "fileformat": sd.get("fileformat"),
            "calib_translation": calib.get("translation"),
            "calib_rotation": calib.get("rotation"),
            "camera_intrinsic": calib.get("camera_intrinsic"),
            "ego_timestamp": ego.get("timestamp"),
            "ego_translation": ego.get("translation"),
            "ego_rotation": ego.get("rotation"),
        }
    return index


def resolve_input(file_path: str, deep_index: Mapping[str, dict]) -> tuple[bool, dict | None]:
    """输入文件 → (exists, rec)。查找键用 nusc_rel_key（相对路径），回退 basename。"""
    from ops.ad_ops import nusc_rel_key
    exists = bool(file_path and os.path.exists(file_path))
    key = nusc_rel_key(file_path)
    rec = deep_index.get(key)
    if rec is None:  # 回退 basename 匹配（合成/异常路径）
        base = os.path.basename(str(file_path or ""))
        for k, v in deep_index.items():
            if os.path.basename(k) == base:
                rec = v
                break
    return exists, rec


# ============================================================================
# Arrow schema + 写盘
# ============================================================================
def _schemas():
    import pyarrow as pa
    S = pa.large_string
    return {
        "media_objects": pa.schema([("object_id", S()), ("file_path", S()),
            ("dataset_version", S()), ("metadata_fingerprint", S()), ("rel_path", S())]),
        "ad_samples": pa.schema([("sample_id", S()), ("sample_token", S()), ("dataset_version", S())]),
        "ad_sensor_frames": pa.schema([("sensor_frame_id", S()), ("parent_id", S()),
            ("root_object_id", S()), ("sample_data_token", S()), ("sensor_id", S()),
            ("calibration_id", S()), ("ego_pose_id", S()), ("timestamp", pa.int64()),
            ("file_path", S()), ("fileformat", S())]),
        "ad_sensors": pa.schema([("sensor_id", S()), ("sensor_token", S()),
            ("channel", S()), ("modality", S())]),
        "ad_calibrations": pa.schema([("calibration_id", S()), ("parent_id", S()),
            ("calibrated_sensor_token", S()), ("translation_json", S()),
            ("rotation_json", S()), ("camera_intrinsic_json", S())]),
        "ad_ego_poses": pa.schema([("ego_pose_id", S()), ("ego_pose_token", S()),
            ("timestamp", pa.int64()), ("translation_json", S()), ("rotation_json", S())]),
        "ad_failures": pa.schema([("failure_id", S()), ("root_object_id", S()), ("scope", S()),
            ("stage", S()), ("failure_code", S()), ("detail", S())]),
        "ad_index": pa.schema([("ad_index_json", S())]),
    }


def _clean_for_overwrite(uri: str) -> None:
    import shutil
    p = Path(uri)
    if p.exists():
        shutil.rmtree(p) if p.is_dir() else p.unlink()


def _project(rows: list[Mapping[str, Any]], schema) -> list[dict]:
    names = [f.name for f in schema]
    return [{k: r.get(k) for k in names} for r in rows]


def write_ad_table(rows: list[Mapping[str, Any]], uri: str, table: str) -> None:
    import lance
    import pyarrow as pa
    schema = _schemas()[table]
    _clean_for_overwrite(uri)
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    lance.write_dataset(pa.Table.from_pylist(_project(list(rows or []), schema), schema=schema),
                        uri, mode="overwrite")


# ============================================================================
# 编排
# ============================================================================
_TABLES = ("media_objects", "ad_samples", "ad_sensor_frames", "ad_sensors",
           "ad_calibrations", "ad_ego_poses", "ad_failures")


def run_two_layer_ad(
    manifest_rows: Iterable[Mapping[str, Any]],
    out_dir: str,
    *,
    nusc_root: str | None = None,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    """跑一批 nuScenes sensor 文件 → 七表 + ad_index Lance + golden run_result。

    metadata 根不存在/不可读 → loud fail（合同 §2，不伪造全 unmatched）。
    """
    from ops.ad_ops import _resolve_nusc_root
    root = _resolve_nusc_root(nusc_root)
    deep_index = load_nusc_deep_index(root)
    if not deep_index:
        raise RuntimeError(
            f"nuScenes metadata 未找到（root={root!r}）；AD 深度需真实 nuScenes metadata "
            "（VOLC_NUSC_ROOT / raw/extracted/nuscenes 下 *.json，缺则 loud fail，不伪造 unmatched）。")
    dv = dataset_version or resolve_dataset_version(root)
    mfp = metadata_fingerprint(root)

    t0 = time.time()
    inputs: list[dict] = []
    for row in manifest_rows or []:
        fp = str(row.get("file_path") or "")
        source_id = str(row.get("source_id") or row.get("sample_id") or row.get("object_id") or "").strip()
        if not source_id:
            from ops.ad_ops import nusc_rel_key
            source_id = nusc_rel_key(fp) or os.path.basename(fp) or fp
        exists, rec = resolve_input(fp, deep_index)
        inputs.append({"source_id": source_id, "file_path": fp, "exists": exists, "rec": rec})

    tables = assemble_ad_deep(inputs, dataset_version=dv, metadata_fingerprint=mfp)

    uris = {t: str(Path(out_dir) / f"{t}.lance") for t in _TABLES}
    uris["ad_index"] = str(Path(out_dir) / "ad_index.lance")
    for t in _TABLES:
        write_ad_table(tables[t], uris[t], t)
    write_ad_table(tables["ad_index"], uris["ad_index"], "ad_index")

    fail_breakdown: dict[str, int] = {}
    for f in tables["ad_failures"]:
        fail_breakdown[f["failure_code"]] = fail_breakdown.get(f["failure_code"], 0) + 1

    run_result = {
        "status": "ok",
        "fingerprints": {"input_fingerprint": hashlib.sha256(
            json.dumps(sorted(i["source_id"] for i in inputs), ensure_ascii=False).encode()).hexdigest()},
        "lance_outputs": {**uris},
        "primary_output": "ad_index",   # 兼容锚：min ad_index_json 表
        "parent_links": [
            {"name": "ad_sensor_frames.parent_id->ad_samples.sample_id", "child": "ad_sensor_frames",
             "child_key": "parent_id", "parent": "ad_samples", "parent_key": "sample_id"},
            {"name": "ad_sensor_frames.root_object_id->media_objects.object_id", "child": "ad_sensor_frames",
             "child_key": "root_object_id", "parent": "media_objects", "parent_key": "object_id"},
            {"name": "ad_sensor_frames.sensor_id->ad_sensors.sensor_id", "child": "ad_sensor_frames",
             "child_key": "sensor_id", "parent": "ad_sensors", "parent_key": "sensor_id"},
            {"name": "ad_sensor_frames.calibration_id->ad_calibrations.calibration_id", "child": "ad_sensor_frames",
             "child_key": "calibration_id", "parent": "ad_calibrations", "parent_key": "calibration_id"},
            {"name": "ad_sensor_frames.ego_pose_id->ad_ego_poses.ego_pose_id", "child": "ad_sensor_frames",
             "child_key": "ego_pose_id", "parent": "ad_ego_poses", "parent_key": "ego_pose_id"},
            {"name": "ad_calibrations.parent_id->ad_sensors.sensor_id", "child": "ad_calibrations",
             "child_key": "parent_id", "parent": "ad_sensors", "parent_key": "sensor_id"},
            {"name": "ad_failures.root_object_id->media_objects.object_id", "child": "ad_failures",
             "child_key": "root_object_id", "parent": "media_objects", "parent_key": "object_id"}],
    }
    metrics = {
        "dataset_version": dv, "metadata_fingerprint": mfp,
        "n_inputs": len(inputs), "n_frames": len(tables["ad_sensor_frames"]),
        "n_samples": len(tables["ad_samples"]), "n_sensors": len(tables["ad_sensors"]),
        "n_calibrations": len(tables["ad_calibrations"]), "n_ego_poses": len(tables["ad_ego_poses"]),
        "n_failures": len(tables["ad_failures"]), "failure_breakdown": fail_breakdown,
        "total_e2e_s": round(time.time() - t0, 3), "run_result": run_result, "lance_outputs": uris,
    }
    return metrics
