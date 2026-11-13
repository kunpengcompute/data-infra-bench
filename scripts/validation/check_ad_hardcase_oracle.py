#!/usr/bin/env python3
"""pipeline_ad_hardcase_nuscenes（A–I）正确性 oracle：nuScenes 官方 devkit + map-expansion API **独立重算**，
与 Daft 产物逐条比对；同时给出设计文档 §5 要求的评估指标。

不经过 Daft、不读 build_nusc_tables_lance 的 Lance 表（devkit 直接读原始 JSON），检查：

  B  index        : 参照脚本 build_nusc_index_lance 的解析（iter_nusc_index_records，源 JSON 顺序）限定本档范围后
                    按 filename 保留首次出现 == hc_sensor_index（官方元数据少量文件被两条记录引用，口径见 runner B 阶段）
  C  sensors      : 每个输入文件 index_status / 与同 sample LIDAR_TOP 关键帧时差（devkit 时间戳）
  E  object_frames: 全量标注 quality / vru_class / dist / bearing / 转弯 / 转向 / 自车∈路口（NuScenesMap + shapely）
  E  projection   : 抽样相机帧，devkit get_sample_data(box_vis_level=ANY) 可见集合 == 产物 visible 集合
  E  lidar        : 抽样 LIDAR 帧，devkit points_in_box 计数 / 框内最近点平面距离 / lidarseg VRU 点数
  F  candidates   : devkit 重算候选参考集 → 召回率 / 精确率（门禁：两者均为 1）
  G  trend        : 全量候选的前一帧同 instance 距离 → trend_status / approach_delta_m

§5 指标（信息项，不作门禁）：投影落框率（框内 LiDAR 点投到相机后落在该框 2D 外接框内的比例）、
最近行人距离误差、candidates 召回率、indexed/unmatched/missing_file 比例、num_lidar_pts 一致率。

依赖 devkit，跑在独立环境（scripts/env/setup_nusc_oracle_venv.sh），不污染 xarch 主线：
    .venv_nusc_oracle/bin/python scripts/validation/check_ad_hardcase_oracle.py \\
        --metrics-json $OUT/metrics.json --report-json $OUT/oracle.json
退出码：全部通过 0，任一不通过 1。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

DIST_TOL_M = 1e-6
ANGLE_TOL_DEG = 1e-6
DT_TOL_MS = 1e-6
MAX_EXAMPLES = 20


def _read(uri: str, cols: list[str]) -> list[dict]:
    import lance
    return lance.dataset(uri).to_table(columns=cols).to_pylist()


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _yaw(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class _Check:
    def __init__(self, name: str):
        self.name, self.n, self.bad = name, 0, []

    def eq(self, ok: bool, example: dict) -> None:
        self.n += 1
        if not ok:
            self.bad.append(example)

    def report(self) -> dict:
        return {"checked": self.n, "mismatches": len(self.bad), "passed": self.n > 0 and not self.bad,
                "examples": self.bad[:MAX_EXAMPLES]}


def main() -> int:
    ap = argparse.ArgumentParser(description="AD hardcase oracle (nuScenes devkit + map expansion)")
    ap.add_argument("--metrics-json", required=True, help="run_ad_hardcase.py --metrics-json 的产物")
    ap.add_argument("--nusc-root", default=None)
    ap.add_argument("--sample-cams", type=int, default=200)
    ap.add_argument("--sample-lidar", type=int, default=100)
    ap.add_argument("--sample-hitrate", type=int, default=200, help="投影落框率抽样的 (标注, 可见相机) 对数")
    ap.add_argument("--seed", type=int, default=20261014)
    ap.add_argument("--report-json", default=None)
    args = ap.parse_args()

    from nuscenes.map_expansion.map_api import NuScenesMap
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import BoxVisibility, points_in_box, view_points
    from pyquaternion import Quaternion
    from shapely.geometry import Point

    from ops.ad_ops import _resolve_nusc_root
    from runner.ad_hardcase import HardcaseParams

    m = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    p = HardcaseParams(**{k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if k == "queries"
                              else tuple(v) if isinstance(v, list) else v) for k, v in m["params"].items()})
    uris = m["lance_outputs"]
    root = _resolve_nusc_root(args.nusc_root)
    nusc = NuScenes(version=m["dataset_version"], dataroot=root, verbose=False)
    rng = random.Random(args.seed)
    scope = set(m["scene_tokens"])
    scope_samples = {s["token"] for s in nusc.sample if s["scene_token"] in scope}

    # ---------------- B 索引：参照脚本解析口径，先限定范围再 keep-first ----------------
    cB = _Check("b_index")
    from ops.ad_ops import iter_nusc_index_records
    ref_rows, seen = [], set()
    for r in iter_nusc_index_records(root):
        if r["sample_token"] in scope_samples and r["filename"] not in seen:
            seen.add(r["filename"])
            ref_rows.append(r)
    got_idx = {r["filename"]: r for r in _read(uris["hc_sensor_index"], [
        "filename", "basename", "sample_token", "channel", "modality", "timestamp", "sample_data_token",
        "is_key_frame", "fileformat"])}
    cB.eq(set(got_idx) == {r["filename"] for r in ref_rows},
          {"issue": "filename 集合不等", "got": len(got_idx), "ref": len(ref_rows)})
    for r in ref_rows:
        g = got_idx.get(r["filename"])
        if g is None:
            continue
        fields = ("basename", "sample_token", "channel", "modality", "timestamp", "fileformat", "is_key_frame")
        cB.eq(all(g[k] == r[k] for k in fields), {"filename": r["filename"], "got": {k: g[k] for k in fields},
                                                  "ref": {k: r[k] for k in fields}})

    # ---------------- C 传感器：index_status + 与 LIDAR_TOP 关键帧时差 ----------------
    cC = _Check("c_sensors")
    sd_by_file: dict[str, dict] = {}
    for sd in nusc.sample_data:          # 源 JSON 顺序；先限定范围再 keep-first（与 B 索引同口径）
        if sd["sample_token"] in scope_samples:
            sd_by_file.setdefault(sd["filename"], sd)
    status_hist: dict[str, int] = {}
    for r in _read(uris["hc_sensor_records"], ["rel_path", "file_path", "index_status", "sensor_dt_ms"]):
        sd = sd_by_file.get(r["rel_path"])
        exists = Path(r["file_path"]).exists()
        st = "missing_file" if not exists else ("indexed" if sd else "unmatched")
        status_hist[st] = status_hist.get(st, 0) + 1
        dt = None
        if sd:
            lid = nusc.get("sample_data", nusc.get("sample", sd["sample_token"])["data"][p.lidar_channel])
            dt = abs(sd["timestamp"] - lid["timestamp"]) / 1000.0
        got_dt = r["sensor_dt_ms"]
        ok = r["index_status"] == st and (dt is None or (got_dt is not None and abs(got_dt - dt) <= DT_TOL_MS))
        cC.eq(ok, {"rel_path": r["rel_path"], "got": [r["index_status"], r["sensor_dt_ms"]], "ref": [st, dt]})

    # ---------------- E 每 sample 上下文：转弯 / 转向 / 自车∈路口 ----------------
    maps: dict[str, list] = {}

    def intersections(location: str):
        if location not in maps:
            nm = NuScenesMap(dataroot=root, map_name=location)
            maps[location] = [nm.extract_polygon(rs["polygon_token"]) for rs in nm.road_segment if rs["is_intersection"]]
        return maps[location]

    def lidar_ego(sample_token: str):
        sd = nusc.get("sample_data", nusc.get("sample", sample_token)["data"][p.lidar_channel])
        return sd, nusc.get("ego_pose", sd["ego_pose_token"])

    ctx_ref: dict[str, dict] = {}
    for st in scope_samples:
        s = nusc.get("sample", st)
        sd, ego = lidar_ego(st)
        rate = None
        if s["prev"]:
            psd, pego = lidar_ego(s["prev"])
            dt = (sd["timestamp"] - psd["timestamp"]) / 1e6
            if dt > 0:
                rate = _wrap(_yaw(ego["rotation"]) - _yaw(pego["rotation"])) / dt
        loc = nusc.get("log", nusc.get("scene", s["scene_token"])["log_token"])["location"]
        pt = Point(ego["translation"][0], ego["translation"][1])
        inter = any(poly.contains(pt) for poly in intersections(loc))
        thr = p.turn_yaw_rate_rad_s
        ctx_ref[st] = {"ego": ego, "lidar_sd": sd, "rate": rate,
                       "is_turning": rate is not None and abs(rate) > thr,
                       "turn_direction": "unknown" if rate is None else
                       ("left" if rate > thr else "right" if rate < -thr else "straight"),
                       "ego_in_intersection": inter}
    cCtx = _Check("e_sample_context")
    for r in _read(uris["hc_sample_context"], ["sample_token", "is_turning", "turn_direction", "ego_in_intersection"]):
        ref = ctx_ref[r["sample_token"]]
        cCtx.eq(all(r[k] == ref[k] for k in ("is_turning", "turn_direction", "ego_in_intersection")),
                {"sample_token": r["sample_token"], "got": r,
                 "ref": {k: ref[k] for k in ("is_turning", "turn_direction", "ego_in_intersection")}})

    # ---------------- E 标注：全量 ----------------
    rider_tok = {a["token"] for a in nusc.attribute if a["name"] == p.rider_attribute}

    def vru_class(ann) -> str | None:
        cat = nusc.get("category", nusc.get("instance", ann["instance_token"])["category_token"])["name"]
        if cat.startswith(p.pedestrian_prefix):
            return "pedestrian"
        if cat in p.cyclist_categories and rider_tok & set(ann["attribute_tokens"]):
            return "cyclist"
        return None

    def sample_complete(st: str) -> bool:
        data = nusc.get("sample", st)["data"]
        return all(ch in data and Path(root, nusc.get("sample_data", data[ch])["filename"]).exists()
                   for ch in p.geometry_channels)

    complete = {st: sample_complete(st) for st in scope_samples}
    ref_anns = [a for a in nusc.sample_annotation if a["sample_token"] in scope_samples]
    ref_frames: dict[str, dict] = {}
    for a in ref_anns:
        c = ctx_ref[a["sample_token"]]
        ego = c["ego"]
        dx, dy = a["translation"][0] - ego["translation"][0], a["translation"][1] - ego["translation"][1]
        q = ("incomplete_sample" if not complete[a["sample_token"]] else
             "no_sensor_support" if a["num_lidar_pts"] + a["num_radar_pts"] == 0 else "ok")
        ref_frames[a["token"]] = {"quality_status": q, "vru_class": vru_class(a), "dist_m": math.hypot(dx, dy),
                                  "bearing_deg": math.degrees(_wrap(math.atan2(dy, dx) - _yaw(ego["rotation"]))),
                                  "is_turning": c["is_turning"], "ego_in_intersection": c["ego_in_intersection"]}
    cE = _Check("e_object_frames")
    got = {r["ann_token"]: r for r in _read(uris["hc_object_frames"], [
        "ann_token", "quality_status", "vru_class", "dist_m", "bearing_deg", "is_turning", "ego_in_intersection",
        "n_visible_cams", "lidar_read_error"])}
    cE.eq(set(got) == set(ref_frames), {"issue": "annotation 集合不等", "got": len(got), "ref": len(ref_frames)})
    ped_err = []
    for t, r in ref_frames.items():
        g = got.get(t)
        if g is None:
            continue
        ok = all(g[k] == r[k] for k in ("quality_status", "vru_class", "is_turning", "ego_in_intersection")) \
            and abs(g["dist_m"] - r["dist_m"]) <= DIST_TOL_M \
            and abs(_wrap(math.radians(g["bearing_deg"] - r["bearing_deg"]))) <= math.radians(ANGLE_TOL_DEG)
        cE.eq(ok, {"ann_token": t, "got": g, "ref": r})
        if r["vru_class"] == "pedestrian":
            ped_err.append(abs(g["dist_m"] - r["dist_m"]))

    # ---------------- E 投影：抽样相机帧 ----------------
    cP = _Check("e_projection")
    proj = _read(uris["hc_camera_projections"], ["ann_token", "cam_sd_token", "visible", "bbox_x0", "bbox_y0",
                                                 "bbox_x1", "bbox_y1"])
    by_cam: dict[str, dict[str, dict]] = {}
    for r in proj:
        by_cam.setdefault(r["cam_sd_token"], {})[r["ann_token"]] = r
    for cam in rng.sample(sorted(by_cam), min(args.sample_cams, len(by_cam))):
        anns = sorted(by_cam[cam])
        _, boxes, _ = nusc.get_sample_data(cam, box_vis_level=BoxVisibility.ANY, selected_anntokens=anns)
        ref_vis = {b.token for b in boxes}
        got_vis = {a for a, r in by_cam[cam].items() if r["visible"]}
        cP.eq(ref_vis == got_vis, {"cam_sd_token": cam, "only_ref": sorted(ref_vis - got_vis),
                                   "only_got": sorted(got_vis - ref_vis)})

    # ---------------- E 点云：抽样 LIDAR 帧（计数 / 最近点距离 / lidarseg）----------------
    cL = _Check("e_lidar")
    ls = _read(uris["hc_lidar_support"], ["ann_token", "lidar_pts_in_box", "nearest_pt_range_m",
                                          "lidarseg_vru_pts_in_box"])
    ls_by = {r["ann_token"]: r for r in ls}
    by_lidar: dict[str, list[str]] = {}
    for a in ref_anns:
        if ref_frames[a["token"]]["quality_status"] == "ok":
            by_lidar.setdefault(ctx_ref[a["sample_token"]]["lidar_sd"]["token"], []).append(a["token"])
    has_seg = bool(getattr(nusc, "lidarseg", None))
    vru_idx = ({i for n, i in nusc.lidarseg_name2idx_mapping.items()
                if n.startswith(p.pedestrian_prefix) or n in p.cyclist_categories} if has_seg else set())
    ann_eq = ann_tot = 0
    for lsd in rng.sample(sorted(by_lidar), min(args.sample_lidar, len(by_lidar))):
        path, boxes, _ = nusc.get_sample_data(lsd, selected_anntokens=by_lidar[lsd])
        pts = LidarPointCloud.from_file(path).points[:3, :]
        labels = None
        if has_seg:
            labels = np.fromfile(str(Path(root, nusc.get("lidarseg", lsd)["filename"])), dtype=np.uint8)
        for b in boxes:
            mask = points_in_box(b, pts)
            k = int(mask.sum())
            near = float(np.hypot(pts[0, mask], pts[1, mask]).min()) if k else None
            seg = int(np.isin(labels[mask], list(vru_idx)).sum()) if labels is not None else None
            g = ls_by.get(b.token) or {}
            ok = g.get("lidar_pts_in_box") == k and g.get("lidarseg_vru_pts_in_box") == seg and (
                (near is None and g.get("nearest_pt_range_m") is None)
                or (near is not None and g.get("nearest_pt_range_m") is not None
                    and abs(g["nearest_pt_range_m"] - near) <= 1e-4))
            cL.eq(ok, {"ann_token": b.token, "got": g, "ref": {"pts": k, "nearest": near, "seg": seg}})
            ann_tot += 1
            ann_eq += int(k == nusc.get("sample_annotation", b.token)["num_lidar_pts"])

    # ---------------- F 候选：devkit 重算参考集 → 召回/精确率 ----------------
    cF = _Check("f_candidates")
    near_vru = [t for t, r in ref_frames.items() if r["quality_status"] == "ok" and r["vru_class"]
                and r["dist_m"] < p.near_m]
    rule_ok = {"turn_or_intersection": lambda r: r["is_turning"] or r["ego_in_intersection"],
               "turn": lambda r: r["is_turning"], "intersection": lambda r: r["ego_in_intersection"],
               "none": lambda r: True}[p.scene_rule]
    ref_cand = set()
    for t in near_vru:
        a = nusc.get("sample_annotation", t)
        data = nusc.get("sample", a["sample_token"])["data"]
        vis = any(nusc.get_sample_data(data[ch], box_vis_level=BoxVisibility.ANY, selected_anntokens=[t])[1]
                  for ch in p.cameras)
        if vis and rule_ok(ref_frames[t]):
            ref_cand.add(t)
    cand = _read(uris["hc_candidates"], ["ann_token"])
    got_cand = {r["ann_token"] for r in cand}
    recall = len(got_cand & ref_cand) / len(ref_cand) if ref_cand else None
    precision = len(got_cand & ref_cand) / len(got_cand) if got_cand else None
    cF.eq(got_cand == ref_cand, {"only_ref": sorted(ref_cand - got_cand)[:MAX_EXAMPLES],
                                 "only_got": sorted(got_cand - ref_cand)[:MAX_EXAMPLES]})

    # ---------------- G 趋势：全量 ----------------
    cG = _Check("g_trend")
    inst_dist = {(a["instance_token"], a["sample_token"]): ref_frames[a["token"]]["dist_m"] for a in ref_anns}
    for r in _read(uris["hc_trends"], ["ann_token", "instance_token", "trend_status", "approach_delta_m"]):
        prev = nusc.get("sample", nusc.get("sample_annotation", r["ann_token"])["sample_token"])["prev"]
        pd = inst_dist.get((r["instance_token"], prev)) if prev else None
        if not prev:
            st, delta = "no_prev_sample", None
        elif pd is None:
            st, delta = "no_prev_match", None
        else:
            delta = pd - ref_frames[r["ann_token"]]["dist_m"]
            st = "approaching" if delta > p.approach_min_delta_m else "not_approaching"
        ok = r["trend_status"] == st and (delta is None or abs((r["approach_delta_m"] or 0) - delta) <= DIST_TOL_M)
        cG.eq(ok, {"ann_token": r["ann_token"], "got": [r["trend_status"], r["approach_delta_m"]], "ref": [st, delta]})

    # ---------------- §5 投影落框率：框内 LiDAR 点投到可见相机后落在 2D 外接框内的比例 ----------------
    pairs = [(r["ann_token"], r["cam_sd_token"], r) for r in proj if r["visible"]]
    hit_rates = []
    for ann_t, cam_t, r in rng.sample(pairs, min(args.sample_hitrate, len(pairs))):
        a = nusc.get("sample_annotation", ann_t)
        lsd = nusc.get("sample_data", nusc.get("sample", a["sample_token"])["data"][p.lidar_channel])
        _, boxes, _ = nusc.get_sample_data(lsd["token"], selected_anntokens=[ann_t])
        pc = LidarPointCloud.from_file(str(Path(root, lsd["filename"])))
        inbox = points_in_box(boxes[0], pc.points[:3, :])
        if not inbox.any():
            continue
        pc.points = pc.points[:, inbox]
        # devkit map_pointcloud_to_image 同式：lidar → ego(lidar 时刻) → global → ego(相机时刻) → camera
        cs = nusc.get("calibrated_sensor", lsd["calibrated_sensor_token"])
        pc.rotate(Quaternion(cs["rotation"]).rotation_matrix); pc.translate(np.array(cs["translation"]))
        ep = nusc.get("ego_pose", lsd["ego_pose_token"])
        pc.rotate(Quaternion(ep["rotation"]).rotation_matrix); pc.translate(np.array(ep["translation"]))
        csd = nusc.get("sample_data", cam_t)
        ep2 = nusc.get("ego_pose", csd["ego_pose_token"])
        pc.translate(-np.array(ep2["translation"])); pc.rotate(Quaternion(ep2["rotation"]).rotation_matrix.T)
        cs2 = nusc.get("calibrated_sensor", csd["calibrated_sensor_token"])
        pc.translate(-np.array(cs2["translation"])); pc.rotate(Quaternion(cs2["rotation"]).rotation_matrix.T)
        front = pc.points[2, :] > 1.0
        if not front.any():
            hit_rates.append(0.0)
            continue
        uv = view_points(pc.points[:3, front], np.array(cs2["camera_intrinsic"]), normalize=True)
        inside = ((uv[0] >= r["bbox_x0"]) & (uv[0] <= r["bbox_x1"]) & (uv[1] >= r["bbox_y0"]) & (uv[1] <= r["bbox_y1"]))
        hit_rates.append(float(inside.sum()) / float(inbox.sum()))

    checks = [cB, cC, cCtx, cE, cP, cL, cF, cG]
    report = {
        "dataset_version": m["dataset_version"], "tier": m.get("tier"), "n_scenes": len(scope), "seed": args.seed,
        "checks": {c.name: c.report() for c in checks},
        "metrics_doc_s5": {
            "index_status_breakdown_ref": status_hist,
            "projection_hit_rate_mean": round(float(np.mean(hit_rates)), 4) if hit_rates else None,
            "projection_hit_rate_pairs": len(hit_rates),
            "nearest_pedestrian_dist_abs_err_max_m": max(ped_err) if ped_err else None,
            "candidate_recall": recall, "candidate_precision": precision,
            "n_reference_candidates": len(ref_cand),
            "lidar_pts_eq_num_lidar_pts": ann_eq, "lidar_pts_compared": ann_tot,
            "lidarseg_used": has_seg,
        },
    }
    report["passed"] = all(v["passed"] for v in report["checks"].values())
    # 被核对的是哪一次 S1 运行：联合产线 pipeline_ad_hardcase_video 用它把本报告与 S1 结果、S2 冻结记录对上
    ident = sorted(json.dumps({"ann_token": r["ann_token"], "sample_token": r["sample_token"]}, sort_keys=True,
                              ensure_ascii=True, separators=(",", ":"))
                   for r in _read(uris["hc_events"], ["sample_token", "ann_token"]))
    report["s1_run"] = {"metrics_sha256": hashlib.sha256(Path(args.metrics_json).read_bytes()).hexdigest(),
                        "input_fingerprint": ((m.get("run_result") or {}).get("fingerprints") or {}).get("input_fingerprint"),
                        "hc_events_uri": uris.get("hc_events"), "image_scope": m.get("image_scope"),
                        "hc_events_identity_sha256": hashlib.sha256("\n".join(ident).encode()).hexdigest()}
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(text, encoding="utf-8")
    brief = {k: v for k, v in report.items() if k != "checks"}
    brief["checks"] = {n: {x: c[x] for x in ("checked", "mismatches", "passed")} for n, c in report["checks"].items()}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
