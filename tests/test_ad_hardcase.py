"""AD hardcase pipeline（runner/ad_hardcase.py，A–I）：纯几何单测 + 合成小 nuScenes 端到端语义 + golden 负例。

几何口径对 nuScenes devkit 的逐条比对在 scripts/validation/check_ad_hardcase_oracle.py（真实数据上跑）；
这里的合成数据只验机制与语义分支，不产生任何性能/业务结论。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from runner.ad_hardcase import (
    DEFAULT_SCOPE_CONFIG, HardcaseParams, boxes_to_sensor, camera_visibility, describe_event, load_tier,
    point_in_polygon, points_in_box_count, points_in_box_mask, quat_to_rotmat, read_lidar_points,
    read_lidarseg_labels,
)

# nuScenes CAM_FRONT 典型外参：相机 z 前/x 右/y 下 → ego x 前/y 左/z 上
CAM_Q = [0.5, -0.5, 0.5, -0.5]
K = [[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]
IDQ = [1.0, 0.0, 0.0, 0.0]


def _yaw_q(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


# ---------------------------------------------------------------------------
# 纯几何
# ---------------------------------------------------------------------------
def test_quat_to_rotmat_identity_and_camera_axes():
    assert np.allclose(quat_to_rotmat([IDQ])[0], np.eye(3))
    r = quat_to_rotmat([CAM_Q])[0]
    assert np.allclose(r, [[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    # 非归一化输入先归一化（同 pyquaternion）
    assert np.allclose(quat_to_rotmat([[2.0, 0, 0, 0]])[0], np.eye(3))


def test_box_corners_order_matches_devkit():
    # 恒等位姿下角点 = devkit Box.corners()：x=l/2·[1,1,1,1,-1,-1,-1,-1] 等
    c = boxes_to_sensor([[10, 20, 1]], [[2.0, 4.0, 1.0]], [IDQ],
                        [[0, 0, 0]], [IDQ], [[0, 0, 0]], [IDQ])[0]
    assert np.allclose(c[0], 10 + np.array([2, 2, 2, 2, -2, -2, -2, -2]))
    assert np.allclose(c[1], 20 + np.array([1, -1, -1, 1, 1, -1, -1, 1]))
    assert np.allclose(c[2], 1 + np.array([0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5]))


def test_boxes_to_sensor_applies_ego_then_sensor_inverse():
    # ego 在 (10,0,0) 朝 +y（yaw=90°）；global (10,5,0) 的框在 ego 正前方 5m
    c = boxes_to_sensor([[10, 5, 0]], [[1, 1, 1]], [IDQ],
                        [[10, 0, 0]], [_yaw_q(math.pi / 2)], [[0, 0, 0]], [IDQ])[0]
    assert np.allclose(c.mean(axis=1), [5, 0, 0], atol=1e-12)
    # 再挂 CAM_FRONT 外参 → 相机坐标 z=5（正前方）
    cc = boxes_to_sensor([[10, 5, 0]], [[1, 1, 1]], [IDQ],
                         [[10, 0, 0]], [_yaw_q(math.pi / 2)], [[0, 0, 0]], [CAM_Q])[0]
    assert np.allclose(cc.mean(axis=1), [0, 0, 5], atol=1e-12)


def test_camera_visibility_front_behind_and_bbox():
    front = boxes_to_sensor([[7, 0, 0]], [[0.6, 0.6, 1.8]], [IDQ], [[0, 0, 0]], [IDQ], [[0, 0, 0]], [CAM_Q])
    behind = boxes_to_sensor([[-7, 0, 0]], [[0.6, 0.6, 1.8]], [IDQ], [[0, 0, 0]], [IDQ], [[0, 0, 0]], [CAM_Q])
    res = camera_visibility(np.concatenate([front, behind]), [K, K], [1600, 1600], [900, 900])
    assert res["visible"].tolist() == [True, False]
    assert res["in_front"].tolist() == [True, False]
    assert res["n_corners_in_image"][0] == 8
    assert 0 < res["bbox_x0"][0] < 800 < res["bbox_x1"][0] < 1600
    assert np.isnan(res["bbox_x0"][1])   # 全在相机后方 → bbox 为 null


def test_points_in_box_count_inclusive_bounds():
    corners = boxes_to_sensor([[0, 0, 0]], [[2, 2, 2]], [IDQ], [[0, 0, 0]], [IDQ], [[0, 0, 0]], [IDQ])[0]
    pts = np.array([[0, 0, 0], [1, 1, 1], [0.99, -0.99, 0], [1.01, 0, 0], [0, 0, -1.5]], dtype=np.float32).T
    assert points_in_box_count(pts, corners) == 3   # 边界点计入（devkit 用 <=）


def test_read_lidar_points_rejects_malformed(tmp_path):
    good = tmp_path / "a.bin"
    np.arange(10, dtype=np.float32).tofile(good)
    assert read_lidar_points(str(good)).shape == (3, 2)
    bad = tmp_path / "b.bin"
    np.arange(7, dtype=np.float32).tofile(bad)
    with pytest.raises(ValueError):
        read_lidar_points(str(bad))


def test_committed_scene_tiers_nested_and_pinned():
    tv = {t: load_tier(DEFAULT_SCOPE_CONFIG, "v1.0-trainval", t)["names"] for t in ("s10", "s100", "all")}
    assert (len(tv["s10"]), len(tv["s100"]), len(tv["all"])) == (10, 100, 850)
    assert set(tv["s10"]) < set(tv["s100"]) < set(tv["all"])
    assert load_tier(DEFAULT_SCOPE_CONFIG, "v1.0-mini", "s10")["names"] == tv["s10"]   # 官方 mini 10 scene
    with pytest.raises(ValueError):
        load_tier(DEFAULT_SCOPE_CONFIG, "v1.0-trainval", "s37")              # 只认已提交分档


def test_load_tier_rejects_edited_names(tmp_path):
    cfg = json.loads(Path(DEFAULT_SCOPE_CONFIG).read_text(encoding="utf-8"))
    cfg["datasets"]["v1.0-trainval"]["tiers"]["s10"]["scene_names"][0] = "scene-9999"
    p = tmp_path / "tiers.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="names_sha256"):
        load_tier(p, "v1.0-trainval", "s10")


def test_camera_visibility_straddling_box_not_visible_like_devkit():
    # 大框一半角点在相机后方：devkit 1.2.0 box_in_image(ANY) 要求 8 角点全部 z>0.1 → 不可见
    big = boxes_to_sensor([[1.0, 0, 0]], [[2.0, 6.0, 2.0]], [IDQ], [[0, 0, 0]], [IDQ], [[0, 0, 0]], [CAM_Q])
    res = camera_visibility(big, [K], [1600], [900])
    assert res["n_corners_in_image"][0] > 0
    assert res["visible"].tolist() == [False] and res["in_front"].tolist() == [False]


def test_points_in_box_mask_matches_count():
    corners = boxes_to_sensor([[0, 0, 0]], [[2, 2, 2]], [IDQ], [[0, 0, 0]], [IDQ], [[0, 0, 0]], [IDQ])[0]
    pts = np.random.default_rng(0).uniform(-2, 2, size=(3, 500)).astype(np.float32)
    assert int(points_in_box_mask(pts, corners).sum()) == points_in_box_count(pts, corners)


def test_read_lidarseg_labels_rejects_count_mismatch(tmp_path):
    p = tmp_path / "x_lidarseg.bin"
    np.arange(5, dtype=np.uint8).tofile(p)
    assert read_lidarseg_labels(str(p), 5).tolist() == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        read_lidarseg_labels(str(p), 6)


def test_point_in_polygon_with_hole():
    sq = ([-2, 2, 2, -2], [-2, -2, 2, 2])
    hole = ([[-1, 1, 1, -1]], [[-1, -1, 1, 1]])
    assert point_in_polygon(1.5, 0, *sq) and not point_in_polygon(3, 0, *sq)
    assert not point_in_polygon(0, 0, *sq, *hole) and point_in_polygon(1.5, 0, *sq, *hole)


def test_describe_event_template():
    t = describe_event({"vru_class": "pedestrian", "dist_m": 5.24, "bearing_deg": 45.0, "approach_rate_mps": 1.3,
                        "is_turning": True, "turn_direction": "right", "ego_in_intersection": True,
                        "scene_description": "Night, rain, ped crossing", "visible_cams": ["CAM_FRONT"]})
    assert t == ("night, rain, at an intersection, ego vehicle turning right, pedestrian 5.2 m to the left "
                 "approaching at 1.3 m/s, visible in CAM_FRONT")


# ---------------------------------------------------------------------------
# 合成小 nuScenes 端到端（只验机制与语义分支，不产生任何性能/业务结论；需 daft/lance）
# ---------------------------------------------------------------------------
# 6 路相机朝向（绕 ego z 的偏航，度）；内参同 K（水平半视场 ≈38.7°），覆盖近似 360°
CAM_YAW_DEG = {"CAM_FRONT": 0, "CAM_FRONT_LEFT": 55, "CAM_FRONT_RIGHT": -55,
               "CAM_BACK": 180, "CAM_BACK_LEFT": 110, "CAM_BACK_RIGHT": -110}
RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
PCD_HEADER = b"# .PCD v0.7 - Point Cloud Data file format\n"
SEG_IDX = {"human.pedestrian.adult": 2, "vehicle.bicycle": 14, "vehicle.car": 17}


def _tiny_jpeg() -> bytes:
    """能被 J 阶段真正解码的小 JPEG（16×9）；D 阶段只看文件头，J 才真解码。"""
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (16, 9), (120, 80, 40)).save(buf, "JPEG")
    return buf.getvalue()


JPEG = _tiny_jpeg()
BROKEN_JPEG = b"\xff\xd8" + b"not a jpeg" * 4     # 文件头合法（过得了 D）但解不了码（J 必须报出来）


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _write_synthetic_nusc(root: Path, *, lidar_s4_missing: bool = True, drop_sd: str | None = None,
                          broken_jpeg: str | None = None) -> None:
    """1 scene × 5 sample × 12 路关键帧（6 CAM + LIDAR_TOP + 5 RADAR）+ map-expansion + lidarseg：

    - 自车 s1–s2 停在路口多边形内（原点），s3–s5 在 100m 外；s2→s3 偏航 0.1rad/0.5s → s3 转弯
    - 行人在车前 7→6→6.05→5→4m；s4 LIDAR 文件缺失（lidar_s4_missing）、s5 lidarseg 标签数与点数不符
    - 骑行者在车后 6m（只有 CAM_BACK 可见）；车内 0.3m 小行人（6 路都不可见）；汽车（非 VRU）；0 点行人
    - RADAR_FRONT_LEFT@s1 时间戳偏 200ms（sync_out_of_range）、RADAR_FRONT@s2 文件头坏（file_unhealthy）
    drop_sd：删掉一条 sample_data 记录，模拟某 sample 缺整路通道 metadata。
    """
    meta = root / "v1.0-test"
    meta.mkdir(parents=True)
    T = {k: [] for k in ("scene", "log", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor",
                         "sample_annotation", "instance", "category", "attribute", "visibility", "lidarseg")}
    T["log"].append({"token": "log0", "logfile": "f", "vehicle": "v", "date_captured": "d", "location": "boston"})
    T["scene"].append({"token": "sc0", "log_token": "log0", "nbr_samples": 5, "first_sample_token": "s1",
                       "last_sample_token": "s5", "name": "scene-0001", "description": "Night, ped crossing"})
    T["sensor"].append({"token": "sen_LIDAR_TOP", "channel": "LIDAR_TOP", "modality": "lidar"})
    T["calibrated_sensor"].append({"token": "cs_LIDAR_TOP", "sensor_token": "sen_LIDAR_TOP", "translation": [0, 0, 0],
                                   "rotation": IDQ, "camera_intrinsic": []})
    for ch, deg in CAM_YAW_DEG.items():
        T["sensor"].append({"token": f"sen_{ch}", "channel": ch, "modality": "camera"})
        T["calibrated_sensor"].append({"token": f"cs_{ch}", "sensor_token": f"sen_{ch}", "translation": [0, 0, 0],
                                       "rotation": _qmul(_yaw_q(math.radians(deg)), CAM_Q), "camera_intrinsic": K})
    for ch in RADARS:
        T["sensor"].append({"token": f"sen_{ch}", "channel": ch, "modality": "radar"})
        T["calibrated_sensor"].append({"token": f"cs_{ch}", "sensor_token": f"sen_{ch}", "translation": [0, 0, 0],
                                       "rotation": IDQ, "camera_intrinsic": []})
    T["category"] += [{"token": f"cat_{n}", "name": n, "description": "", "index": i} for n, i in SEG_IDX.items()]
    T["attribute"] += [{"token": "att_rider", "name": "cycle.with_rider", "description": ""},
                       {"token": "att_moving", "name": "pedestrian.moving", "description": ""}]
    T["visibility"].append({"token": "4", "level": "v80-100", "description": ""})
    T["instance"] += [
        {"token": "i_ped", "category_token": "cat_human.pedestrian.adult", "nbr_annotations": 5,
         "first_annotation_token": "a_ped_s1", "last_annotation_token": "a_ped_s5"},
        {"token": "i_cyc", "category_token": "cat_vehicle.bicycle", "nbr_annotations": 3,
         "first_annotation_token": "a_cyc_s1", "last_annotation_token": "a_cyc_s3"},
        {"token": "i_car", "category_token": "cat_vehicle.car", "nbr_annotations": 1,
         "first_annotation_token": "a_car_s1", "last_annotation_token": "a_car_s1"},
        {"token": "i_ped0", "category_token": "cat_human.pedestrian.adult", "nbr_annotations": 1,
         "first_annotation_token": "a_ped0_s2", "last_annotation_token": "a_ped0_s2"},
        {"token": "i_hid", "category_token": "cat_human.pedestrian.adult", "nbr_annotations": 1,
         "first_annotation_token": "a_hid_s1", "last_annotation_token": "a_hid_s1"}]
    yaws = {"s1": 0.0, "s2": 0.0, "s3": 0.1, "s4": 0.1, "s5": 0.1}
    ego_x = {"s1": 0.0, "s2": 0.0, "s3": 100.0, "s4": 100.0, "s5": 100.0}
    ped_x = {"s1": 7.0, "s2": 6.0, "s3": 6.05, "s4": 5.0, "s5": 4.0}
    order = ["s1", "s2", "s3", "s4", "s5"]
    for i, s in enumerate(order):
        ts = 1_000_000 + 500_000 * i
        T["sample"].append({"token": s, "timestamp": ts, "prev": order[i - 1] if i else "",
                            "next": order[i + 1] if i < len(order) - 1 else "", "scene_token": "sc0"})
        for ch in ("LIDAR_TOP", *CAM_YAW_DEG, *RADARS):
            kind = "lidar" if ch == "LIDAR_TOP" else ("radar" if ch.startswith("RADAR") else "camera")
            sd, ep = f"sd_{ch}_{s}", f"ep_{ch}_{s}"
            fn = f"samples/{ch}/{s}." + {"lidar": "pcd.bin", "radar": "pcd", "camera": "jpg"}[kind]
            sts = ts + (200_000 if (ch, s) == ("RADAR_FRONT_LEFT", "s1") else 0)
            if sd != drop_sd:
                T["sample_data"].append({"token": sd, "sample_token": s, "ego_pose_token": ep,
                                         "calibrated_sensor_token": f"cs_{ch}", "timestamp": sts,
                                         "fileformat": {"lidar": "pcd", "radar": "pcd", "camera": "jpg"}[kind],
                                         "is_key_frame": True, "height": 900 if kind == "camera" else 0,
                                         "width": 1600 if kind == "camera" else 0,
                                         "filename": fn, "prev": "", "next": ""})
            T["ego_pose"].append({"token": ep, "timestamp": sts, "translation": [ego_x[s], 0, 0],
                                  "rotation": _yaw_q(yaws[s])})
            p = root / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            if kind == "camera":
                p.write_bytes(BROKEN_JPEG if fn == broken_jpeg else JPEG)
            elif kind == "radar":
                p.write_bytes(b"XXXX broken" if (ch, s) == ("RADAR_FRONT", "s2") else PCD_HEADER)
            elif s != "s4" or not lidar_s4_missing:             # s4 的 LIDAR 文件缺失（可选）
                pts = np.zeros((12, 5), np.float32)
                y = yaws[s]                                     # 行人中心换到 LIDAR(=ego) 坐标：绕 z 转 -yaw
                pts[:10, 0], pts[:10, 1] = ped_x[s] * math.cos(y), -ped_x[s] * math.sin(y)   # 10 点在框内
                pts[10:, 0] = 40.0                              # 2 点在框外
                pts.tofile(p)
                seg = root / f"lidarseg/v1.0-test/{sd}_lidarseg.bin"
                seg.parent.mkdir(parents=True, exist_ok=True)
                labels = [SEG_IDX["human.pedestrian.adult"]] * 10 + [0, 0]
                # s5：点云完好（D 文件健康过得去），但 lidarseg 少一个标签 → E 阶段读失败 → hc_failures
                np.array(labels[:-1] if s == "s5" else labels, np.uint8).tofile(seg)
                T["lidarseg"].append({"token": sd, "sample_data_token": sd,
                                      "filename": f"lidarseg/v1.0-test/{sd}_lidarseg.bin"})

    def ann(tok, s, inst, rel, size, attrs=(), nl=5, nr=0):
        T["sample_annotation"].append({
            "token": tok, "sample_token": s, "instance_token": inst, "visibility_token": "4",
            "attribute_tokens": list(attrs), "translation": [ego_x[s] + rel[0], rel[1], rel[2]],
            "size": list(size), "rotation": IDQ, "prev": "", "next": "", "num_lidar_pts": nl, "num_radar_pts": nr})

    for s in order:
        ann(f"a_ped_s{s[1]}", s, "i_ped", (ped_x[s], 0.0, 0.0), (0.6, 0.6, 1.8), ("att_moving",), nl=10)
    for s in order[:3]:
        ann(f"a_cyc_s{s[1]}", s, "i_cyc", (-6.0, 0.0, 0.0), (0.6, 1.8, 1.5), ("att_rider",))
    ann("a_car_s1", "s1", "i_car", (5.0, 3.0, 0.0), (1.8, 4.5, 1.5))
    ann("a_ped0_s2", "s2", "i_ped0", (3.0, 1.0, 0.0), (0.6, 0.6, 1.8), nl=0, nr=0)
    ann("a_hid_s1", "s1", "i_hid", (0.3, 0.0, 0.0), (0.2, 0.2, 0.2))   # 所有相机深度 < 1m → 不可见
    # 范围外 scene-0002 的一个 sample 也引用 s1 的 RADAR_FRONT 文件，且在 sample_data.json 里排在前面
    # （仿官方元数据：同 log 相邻 scene 交界处两条记录共用一帧 RADAR）→ 范围内 s1 仍应关联到自己的记录
    T["scene"].append({"token": "sc1", "log_token": "log0", "nbr_samples": 1, "first_sample_token": "s9",
                       "last_sample_token": "s9", "name": "scene-0002", "description": ""})
    T["sample"].append({"token": "s9", "timestamp": 999_000, "prev": "", "next": "", "scene_token": "sc1"})
    T["ego_pose"].append({"token": "ep_dup", "timestamp": 999_000, "translation": [0, 0, 0], "rotation": IDQ})
    T["sample_data"].insert(0, {"token": "sd_dup_s9", "sample_token": "s9", "ego_pose_token": "ep_dup",
                                "calibrated_sensor_token": "cs_RADAR_FRONT", "timestamp": 999_000,
                                "fileformat": "pcd", "is_key_frame": True, "height": 0, "width": 0,
                                "filename": "samples/RADAR_FRONT/s1.pcd", "prev": "", "next": ""})
    # 相机 sweeps：范围内 s2 两路各一帧；范围外 s9 一帧（不得进清单）
    for sd, s, ch, ts in (("sw_CAM_FRONT_s2", "s2", "CAM_FRONT", 1_300_000), ("sw_CAM_BACK_s2", "s2", "CAM_BACK", 1_300_000),
                          ("sw_CAM_FRONT_s9", "s9", "CAM_FRONT", 900_000)):
        fn = f"sweeps/{ch}/{sd}.jpg"
        T["ego_pose"].append({"token": f"ep_{sd}", "timestamp": ts, "translation": [0, 0, 0], "rotation": IDQ})
        T["sample_data"].append({"token": sd, "sample_token": s, "ego_pose_token": f"ep_{sd}",
                                 "calibrated_sensor_token": f"cs_{ch}", "timestamp": ts, "fileformat": "jpg",
                                 "is_key_frame": False, "height": 900, "width": 1600, "filename": fn,
                                 "prev": "", "next": ""})
        p = root / fn
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(JPEG)
    for name, rows in T.items():
        (meta / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    # map-expansion：原点附近一个路口多边形（自车 s1–s2 在内），远处一个非路口路段
    mp = {"version": "1.3", "node": [{"token": f"n{i}", "x": x, "y": y} for i, (x, y) in enumerate(
              [(-20, -20), (20, -20), (20, 20), (-20, 20), (300, 300), (310, 300), (310, 310)])],
          "polygon": [{"token": "pg0", "exterior_node_tokens": ["n0", "n1", "n2", "n3"], "holes": []},
                      {"token": "pg1", "exterior_node_tokens": ["n4", "n5", "n6"], "holes": []}],
          "road_segment": [{"token": "rs0", "polygon_token": "pg0", "is_intersection": True, "drivable_area_token": ""},
                           {"token": "rs1", "polygon_token": "pg1", "is_intersection": False,
                            "drivable_area_token": ""}]}
    (root / "maps/expansion").mkdir(parents=True)
    (root / "maps/expansion/boston.json").write_text(json.dumps(mp), encoding="utf-8")


def _synthetic_frozen(base: Path, *, complete: bool = False, commit_rollup: bool = False):
    """合成 nuScenes → 表 Lance（含 lidarseg/路口）→ 分档清单 t1=[scene-0001] → 冻结 12 路 sensor manifest。

    complete=False：s4 LIDAR 缺失照实冻结（等价 --allow-missing，机制/诊断口径）；
    complete=True + commit_rollup=True：零缺失且 rollup 写进分档清单（正式口径）。
    """
    from runner.ad_hardcase import (
        _names_sha256, build_sensor_manifest, camera_sweep_manifest_paths, resolve_scene_tokens,
        scope_camera_sweep_files, scope_sensor_files, sensor_manifest_paths, sensor_rollup,
    )
    from scripts.data.build_nusc_tables_lance import build_tables, find_meta_dir

    root = base / "nusc"
    # 诊断口径顺带放一张头合法、内容坏的相机关键帧：D 放行、J 解码失败 → golden 必须报
    _write_synthetic_nusc(root, lidar_s4_missing=not complete,
                          broken_jpeg=None if complete else "samples/CAM_BACK_LEFT/s3.jpg")
    tables = base / "tables" / "v1.0-test"
    build_tables(find_meta_dir(str(root)), tables, root / "maps" / "expansion")
    names = ["scene-0001"]
    tokens = resolve_scene_tokens(tables, names)
    rows = build_sensor_manifest(str(root), scope_sensor_files(tables, tokens, HardcaseParams()))
    rollup = sensor_rollup(rows)
    sweeps = build_sensor_manifest(str(root), scope_camera_sweep_files(tables, tokens))
    sweeps_rollup = sensor_rollup(sweeps)
    cfg = base / "tiers.json"
    cfg.write_text(json.dumps({"datasets": {"v1.0-test": {"tiers": {"t1": {
        "names_sha256": _names_sha256(names), "sensor_rollup_sha256": rollup if commit_rollup else None,
        "camera_sweeps_rollup_sha256": sweeps_rollup if commit_rollup else None,
        "scene_names": names}}}}}), encoding="utf-8")
    jpath, spath = sensor_manifest_paths(tables, "t1")
    jpath.parent.mkdir(parents=True)
    meta = json.loads((tables / "_manifest.json").read_text(encoding="utf-8"))
    for (jp, sp), rs, ru in (((jpath, spath), rows, rollup),
                             (camera_sweep_manifest_paths(tables, "t1"), sweeps, sweeps_rollup)):
        jp.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
        sp.write_text(json.dumps({"rollup_sha256": ru, "names_sha256": _names_sha256(names),
                                  "metadata_fingerprint": meta["fingerprint"]}), encoding="utf-8")
    return root, tables, cfg


def test_sensor_manifest_detects_tamper(tmp_path):
    pytest.importorskip("lance")
    from runner.ad_hardcase import _names_sha256, load_tier, resolve_scene_tokens, verify_sensor_manifest

    root, tables, cfg = _synthetic_frozen(tmp_path)
    tier = load_tier(cfg, "v1.0-test", "t1")
    toks = resolve_scene_tokens(tables, tier["names"])
    fp = json.loads((tables / "_manifest.json").read_text(encoding="utf-8"))["fingerprint"]

    def verify(mode="sha", t=tier, f=fp):
        return verify_sensor_manifest(tables, str(root), t, toks, HardcaseParams(), f, mode=mode)

    v = verify()
    assert v["verified"] and v["n_files"] == 60 and v["n_missing"] == 1    # 5 sample × 12 路，s4 LIDAR 缺
    assert v["formal"] is False                                            # 有缺失 + 未提交 → 只算诊断
    cam = root / "samples/CAM_FRONT/s1.jpg"
    orig = cam.read_bytes()
    cam.write_bytes(orig[:-1] + bytes([orig[-1] ^ 1]))                     # 同字节数、内容变
    assert verify("size")["verified"]                                      # size 档看不出
    with pytest.raises(ValueError, match="不符（sha）"):
        verify("sha")
    cam.write_bytes(orig + b"\x00")
    with pytest.raises(ValueError, match="不符（size）"):
        verify("size")
    cam.write_bytes(orig)
    (root / "samples/LIDAR_TOP/s4.pcd.bin").write_bytes(b"")               # 冻结时缺失的文件冒出来也算变化
    with pytest.raises(ValueError, match="不符"):
        verify("size")
    (root / "samples/LIDAR_TOP/s4.pcd.bin").unlink()
    with pytest.raises(ValueError, match="已提交"):
        verify(t={**tier, "sensor_rollup_sha256": "0" * 64})
    with pytest.raises(ValueError, match="metadata"):
        verify(f="other")
    assert _names_sha256(tier["names"]) == tier["names_sha256"]


def test_camera_sweep_manifest_scope_and_tamper(tmp_path):
    pytest.importorskip("lance")
    from runner.ad_hardcase import (
        camera_sweep_manifest_paths, load_tier, resolve_scene_tokens, scope_camera_sweep_files,
        sensor_manifest_paths, verify_camera_sweep_manifest,
    )

    root, tables, cfg = _synthetic_frozen(tmp_path, complete=True, commit_rollup=True)
    tier = load_tier(cfg, "v1.0-test", "t1")
    toks = resolve_scene_tokens(tables, tier["names"])
    fp = json.loads((tables / "_manifest.json").read_text(encoding="utf-8"))["fingerprint"]
    # 只含范围内相机非关键帧：范围外 s9 的 sweep、关键帧都不在
    assert scope_camera_sweep_files(tables, toks) == [("sweeps/CAM_BACK/sw_CAM_BACK_s2.jpg", "CAM_BACK"),
                                                      ("sweeps/CAM_FRONT/sw_CAM_FRONT_s2.jpg", "CAM_FRONT")]
    # 关键帧清单不受 sweeps 影响：A 阶段输入仍是 60 个文件
    assert len(sensor_manifest_paths(tables, "t1")[0].read_text(encoding="utf-8").splitlines()) == 60

    def verify(t=tier, f=fp):
        return verify_camera_sweep_manifest(tables, str(root), t, toks, f)

    v = verify()
    assert v["verified"] and v["formal"] and v["n_files"] == 2 and v["n_missing"] == 0
    with pytest.raises(ValueError, match="已提交"):
        verify(t={**tier, "camera_sweeps_rollup_sha256": "0" * 64})
    with pytest.raises(ValueError, match="metadata"):
        verify(f="other")
    sw = root / "sweeps/CAM_FRONT/sw_CAM_FRONT_s2.jpg"
    orig = sw.read_bytes()
    sw.write_bytes(orig[:-1] + bytes([orig[-1] ^ 1]))
    with pytest.raises(ValueError, match="不符（sha）"):
        verify()
    sw.write_bytes(orig)
    camera_sweep_manifest_paths(tables, "t1")[0].unlink()
    with pytest.raises(FileNotFoundError, match="freeze_ad_hardcase_sensors"):
        verify()


def test_image_scope_all_requires_sweep_manifest(tmp_path):
    pytest.importorskip("lance")
    from runner.ad_hardcase import camera_sweep_manifest_paths

    root, tables, cfg = _synthetic_frozen(tmp_path, complete=True, commit_rollup=True)
    camera_sweep_manifest_paths(tables, "t1")[0].unlink()
    with pytest.raises(FileNotFoundError, match="freeze_ad_hardcase_sensors"):
        _run(tmp_path, complete=True, commit_rollup=True)


def test_image_scope_none_ignores_sweep_manifest(tmp_path, monkeypatch):
    pytest.importorskip("daft")
    pytest.importorskip("lance")
    from runner.ad_hardcase import camera_sweep_manifest_paths

    _, tables, _ = _synthetic_frozen(tmp_path, complete=True, commit_rollup=True)
    camera_sweep_manifest_paths(tables, "t1")[0].unlink()
    monkeypatch.setenv("VOLC_HC_IMAGE_SCOPE", "none")
    m = _run(tmp_path, complete=True, commit_rollup=True)
    assert m["image_scope"] == "none" and not m.get("camera_sweep_manifest")
    assert "hc_camera_frames" not in m["lance_outputs"]


def test_missing_channel_metadata_fails_loud(tmp_path):
    pytest.importorskip("lance")
    from runner.ad_hardcase import resolve_scene_tokens, scope_sensor_files
    from scripts.data.build_nusc_tables_lance import build_tables, find_meta_dir

    root = tmp_path / "nusc"
    _write_synthetic_nusc(root, drop_sd="sd_RADAR_BACK_LEFT_s2")       # s2 缺整条 RADAR 记录（不是缺文件）
    tables = tmp_path / "tables" / "v1.0-test"
    build_tables(find_meta_dir(str(root)), tables, root / "maps" / "expansion")
    with pytest.raises(ValueError, match=r"\('s2', 'RADAR_BACK_LEFT', 0\)"):
        scope_sensor_files(tables, resolve_scene_tokens(tables, ["scene-0001"]), HardcaseParams())


def _stub_vector_fn(ctx):
    """测试替身：确定性 384 维单位向量（只验 H/I 链路与 schema，不作语义声明；真模型走 LAS vectorize_mapper）。"""
    import hashlib

    def f(s):
        v = np.frombuffer(hashlib.sha512((s or "").encode()).digest() * 6, dtype=np.uint8)[:384].astype(np.float64)
        v = v - v.mean()
        return [float(x) for x in v / np.linalg.norm(v)]
    return f


def _run(base, *, complete, commit_rollup, model_chain=True, checkpoint_uri=None, out="out"):
    import runner.ad_hardcase as H
    root, tables, cfg = (base / "nusc", base / "tables" / "v1.0-test", base / "tiers.json") \
        if (base / "tiers.json").exists() else _synthetic_frozen(base, complete=complete, commit_rollup=commit_rollup)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(H, "_vector_fn", _stub_vector_fn)
        return H.run_ad_hardcase(str(tables), str(base / out), nusc_root=str(root), tier="t1", scope_config=cfg,
                                 model_chain=model_chain, checkpoint_uri=checkpoint_uri)


@pytest.fixture(scope="module")
def hardcase_run(tmp_path_factory):
    """诊断口径（s4 LIDAR 缺失照实冻结）：覆盖 missing_file / incomplete_sample 分支。"""
    pytest.importorskip("daft")
    pytest.importorskip("lance")
    return _run(tmp_path_factory.mktemp("hc"), complete=False, commit_rollup=False)


@pytest.fixture(scope="module")
def hardcase_formal_run(tmp_path_factory):
    """正式口径：12 路齐全、零缺失、rollup 已提交（s5 坏点云/RADAR 坏头与时差仍在 → 失败路由也走正式 golden）。"""
    pytest.importorskip("daft")
    pytest.importorskip("lance")
    base = tmp_path_factory.mktemp("hc_formal")
    m = _run(base, complete=True, commit_rollup=True, checkpoint_uri=str(base / "ckpt.lance"))
    m2 = _run(base, complete=True, commit_rollup=True, checkpoint_uri=str(base / "ckpt.lance"), out="out2")
    return m, m2


def _rows(m, table, key="ann_token"):
    import lance
    return {r[key]: r for r in lance.dataset(m["lance_outputs"][table]).to_table().to_pylist()}


def _proj(m):
    import lance
    return {(r["ann_token"], r["channel"]): r
            for r in lance.dataset(m["lance_outputs"]["hc_camera_projections"]).to_table().to_pylist()}


def test_e2e_abcd_sensor_index_association_quality(hardcase_run):
    m = hardcase_run
    s = m["summary"]
    assert s["n_manifest_rows"] == 60 and s["n_index_rows"] == s["scope_sample_data_rows"] == 62   # 60 关键帧 + 2 相机 sweeps
    assert s["index_status_breakdown"] == {"indexed": 59, "missing_file": 1}
    rec = _rows(m, "hc_sensor_records", "rel_path")
    assert rec["samples/RADAR_FRONT_LEFT/s1.pcd"]["sensor_dt_ms"] == pytest.approx(200.0)
    assert '"index_status": "indexed"' in rec["samples/CAM_FRONT/s1.jpg"]["ad_index_json"]   # LAS join 原样产物
    sf = {r["rel_path"]: r for r in _rows(m, "hc_sensor_failures", "file_path").values()}
    assert {k: v["failure_code"] for k, v in sf.items()} == {
        "samples/LIDAR_TOP/s4.pcd.bin": "missing_file", "samples/RADAR_FRONT_LEFT/s1.pcd": "sync_out_of_range",
        "samples/RADAR_FRONT/s2.pcd": "file_unhealthy"}
    assert sf["samples/RADAR_FRONT/s2.pcd"]["health_reason"] == "bad_pcd_header"
    of = _rows(m, "hc_object_frames")
    assert len(of) == 11 and s["n_duplicate_annotations"] == 0
    assert of["a_ped_s4"]["quality_status"] == "incomplete_sample"          # s4 缺 LIDAR → 七路不全
    assert of["a_ped0_s2"]["quality_status"] == "no_sensor_support"
    assert of["a_car_s1"]["vru_class"] is None
    assert of["a_cyc_s1"]["vru_class"] == "cyclist" and of["a_ped_s1"]["vru_class"] == "pedestrian"


def test_b_index_matches_reference_script(hardcase_run):
    """B 索引 == 参照脚本解析口径（源 JSON 顺序）限定范围后 keep-first；范围外重复引用不抢范围内文件。"""
    import lance
    from ops.ad_ops import iter_nusc_index_records
    root = Path(hardcase_run["lance_outputs"]["hc_sensor_index"]).parents[1] / "nusc"
    ref: dict = {}
    for r in iter_nusc_index_records(str(root)):
        if r["sample_token"] != "s9":                     # scene-0002 不在 t1 范围
            ref.setdefault(r["filename"], r)
    got = {r["filename"]: r for r in lance.dataset(hardcase_run["lance_outputs"]["hc_sensor_index"]).to_table().to_pylist()}
    assert set(got) == set(ref)
    for k in ("basename", "sample_token", "channel", "modality", "timestamp", "sample_data_token", "is_key_frame"):
        assert all(got[f][k] == ref[f][k] for f in ref), k
    assert got["samples/RADAR_FRONT/s1.pcd"]["sample_data_token"] == "sd_RADAR_FRONT_s1"
    s = hardcase_run["summary"]
    assert s["files_also_referenced_out_of_scope"] == ["samples/RADAR_FRONT/s1.pcd"]
    assert s["n_index_duplicate_filenames_dropped"] == 0 and s["index_duplicate_filenames_in_scope"] == []
    rec = _rows(hardcase_run, "hc_sensor_records", "rel_path")["samples/RADAR_FRONT/s1.pcd"]
    assert rec["sample_token"] == "s1" and rec["sensor_dt_ms"] == pytest.approx(0.0)


def test_e2e_e_geometry_context_lidar(hardcase_run):
    m = hardcase_run
    sc = _rows(m, "hc_sample_context", "sample_token")
    assert [sc[s]["ego_in_intersection"] for s in ("s1", "s2", "s3", "s4", "s5")] == [True, True, False, False, False]
    assert sc["s3"]["is_turning"] and sc["s3"]["turn_direction"] == "left"   # 正偏航角速度 = 左转
    assert sc["s3"]["ego_yaw_rate"] == pytest.approx(0.2) and sc["s1"]["turn_direction"] == "unknown"
    of = _rows(m, "hc_object_frames")
    assert of["a_ped_s2"]["dist_m"] == pytest.approx(6.0) and of["a_ped_s3"]["dist_m"] == pytest.approx(6.05)
    assert abs(of["a_cyc_s1"]["bearing_deg"]) == pytest.approx(180.0)
    proj = _proj(m)
    assert {c for (a, c) in proj if a == "a_hid_s1"} == set(CAM_YAW_DEG)      # 每个合格标注恰 6 路投影
    assert {c for (a, c), r in proj.items() if a == "a_ped_s1" and r["visible"]} == {"CAM_FRONT"}
    assert {c for (a, c), r in proj.items() if a == "a_cyc_s1" and r["visible"]} == {"CAM_BACK"}
    assert not any(r["visible"] for (a, _), r in proj.items() if a == "a_hid_s1")
    assert len(proj) == 9 * 6                                                 # 11 标注 - 2 质量失败
    ls = _rows(m, "hc_lidar_support")
    assert ls["a_ped_s1"]["lidar_pts_in_box"] == 10 and ls["a_ped_s1"]["lidarseg_vru_pts_in_box"] == 10
    assert ls["a_ped_s1"]["nearest_pt_range_m"] == pytest.approx(7.0, abs=1e-5)
    assert ls["a_cyc_s1"]["lidar_pts_in_box"] == 0 and ls["a_cyc_s1"]["nearest_pt_range_m"] is None
    assert "lidarseg" in ls["a_ped_s5"]["lidar_read_error"]
    fails = _rows(m, "hc_failures")
    assert {k: v["failure_code"] for k, v in fails.items()} == {
        "a_ped_s4": "incomplete_sample", "a_ped0_s2": "no_sensor_support", "a_ped_s5": "lidar_read_error"}


def test_e2e_fg_rules_trend(hardcase_run):
    m = hardcase_run
    cand = _rows(m, "hc_candidates")
    # 路口(s1,s2) 或 转弯(s3) 的近距离可见 VRU；车内小行人不可见；s5 点云坏
    assert set(cand) == {"a_ped_s1", "a_ped_s2", "a_ped_s3", "a_cyc_s1", "a_cyc_s2", "a_cyc_s3"}
    tr = _rows(m, "hc_trends")
    assert {k: v["trend_status"] for k, v in tr.items()} == {
        "a_ped_s1": "no_prev_sample", "a_ped_s2": "approaching", "a_ped_s3": "not_approaching",
        "a_cyc_s1": "no_prev_sample", "a_cyc_s2": "not_approaching", "a_cyc_s3": "not_approaching"}
    assert tr["a_ped_s2"]["approach_delta_m"] == pytest.approx(1.0)
    assert tr["a_ped_s2"]["approach_rate_mps"] == pytest.approx(2.0)
    assert set(_rows(m, "hc_events")) == {"a_ped_s2"}
    s = m["summary"]
    assert s["funnel"] == {"n_vru_ok": 9 - 2, "n_near": 7, "n_near_visible": 6, "n_candidates": 6}
    assert s["ok_xor_failure_ok"] and s["events_eq_approaching"] and s["projection_full_camera_coverage"]


def test_e2e_hi_vectorize_query_clips(hardcase_run):
    m = hardcase_run
    d = _rows(m, "hc_event_descriptions")
    assert d["a_ped_s2"]["description"].startswith("night, no rain, at an intersection, ego vehicle driving straight, "
                                                   "pedestrian 6.0 m ahead approaching at 2.0 m/s")
    assert d["a_ped_s2"]["tag_night"] and d["a_ped_s2"]["tag_intersection"]
    assert m["summary"]["embedding_type"] == "fixed_size_list<item: float>[384]"
    q = list(_rows(m, "hc_query_results", "query_name").values())
    assert {r["query_name"] for r in q} == {n for n, _, _ in HardcaseParams().queries} and all(r["rank"] == 1 for r in q)
    assert m["tag_filter_matches"]["night_intersection_pedestrian"] == 1
    clips = _rows(m, "hc_regression_clips")
    assert set(clips) == {"a_ped_s2"} and len(clips["a_ped_s2"]["sensor_records"]) == 12
    st = list(_rows(m, "hc_scene_stats", "scene_token").values())[0]
    assert (st["n_candidates"], st["n_events"], st["n_intersection_events"], st["n_turning_events"]) == (6, 1, 1, 0)
    assert set(m["stage_metrics"]) == {"a_read", "b_index", "c_associate", "d_quality", "e_geometry", "f_rules",
                                       "g_trend", "h_describe", "h_embed", "i_query", "j_camera"}
    assert m["image_scope"] == "all"         # J 默认解码全部相机帧：30 关键帧 + 范围内 2 sweeps（范围外 s9 不算）
    s = m["summary"]
    assert (s["n_camera_frames"], s["n_expected_camera_frames"], s["camera_frames_complete"]) == (32, 32, True)
    assert s["camera_sweeps_match_index"] and m["camera_sweep_manifest"]["n_files"] == 2
    assert s["n_image_failed"] == 1                                    # 坏 JPEG 不被静默吞掉
    cf = {r["sample_data_token"]: r for r in _rows(m, "hc_camera_frames", "sample_data_token").values()}
    assert cf["sd_CAM_BACK_LEFT_s3"]["image_ok"] is False and cf["sd_CAM_FRONT_s1"]["image_ok"] is True
    assert all(v["wall_s"] >= 0 and v["rows_processed"] is not None for v in m["stage_metrics"].values())


def _contract():
    golden = json.loads(Path("configs/golden_acceptance.json").read_text(encoding="utf-8"))
    return {**golden["defaults"], **golden["pipelines"]["pipeline_ad_hardcase_nuscenes"],
            "pipeline_id": "pipeline_ad_hardcase_nuscenes"}


def test_golden_rejects_diagnostic_freeze(hardcase_run):
    """--allow-missing / 未回填 rollup 的运行：其余检查都过，正式 golden 只因输入冻结不完整而拒收。"""
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    c = _contract()
    assert hardcase_run["sensor_manifest"]["formal"] is False
    errs = check_golden(c, extract_observed(hardcase_run["run_result"], c, root="/"))
    assert len(errs) == 5 and any("1 个缺失文件" in e for e in errs) and any("sensor rollup 未回填提交" in e for e in errs), errs
    assert any("camera_sweeps rollup 未回填提交" in e for e in errs), errs
    assert any("未冻结的相机 sweeps" in e for e in errs), errs
    assert any("1 帧读取或解码失败" in e for e in errs), errs


def test_golden_formal_passes_incremental_clips_and_catches_broken(hardcase_formal_run):
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    m, m2 = hardcase_formal_run
    assert m["sensor_manifest"]["formal"] is True and m["sensor_manifest"]["n_missing"] == 0
    # s4 点云在且 5.0m 接近，但 s4 自车既不在路口也不转弯 → F 场景条件挡掉，不成事件
    assert set(_rows(m, "hc_events")) == {"a_ped_s2"}
    contract = _contract()
    obs = extract_observed(m["run_result"], contract, root="/")
    assert check_golden(contract, obs) == []
    # 第二次运行共用 checkpoint：LAS anti_join 只导出新事件 → 0 条，golden 仍通过
    assert m2["run_result"]["clip_checkpoint_preexisting"] and m2["summary"]["n_regression_clips"] == 0
    assert check_golden(contract, extract_observed(m2["run_result"], contract, root="/")) == []
    for key, msg in (("lidar_failures_routed_ok", "点云读取失败未正确路由"), ("scope_frozen", "已提交分档"),
                     ("sensor_manifest_verified", "sensor manifest"), ("sensor_rollup_committed", "未回填提交"),
                     ("projection_full_camera_coverage_ok", "6 路相机"), ("candidates_eq_rules_ok", "按 params"),
                     ("index_key_unique", "B 索引"), ("clips_ok", "回归集"), ("embeddings_eq_events_ok", "H 向量")):
        bad = json.loads(json.dumps(obs))
        bad["ad_hardcase"][key] = False
        assert any(msg in e for e in check_golden(contract, bad)), key
    assert m["summary"]["n_image_failed"] == 0 and m["summary"]["camera_frames_complete"]   # 正式口径 J 全成功
    for patch, msg in (({"camera_frames_complete_ok": False}, "应解码的相机帧集合不一致"),
                       ({"n_image_failed": 2}, "2 帧读取或解码失败"),
                       ({"image_scope": "all", "image_inputs_frozen": False}, "未冻结的相机 sweeps"),
                       ({"camera_sweep_manifest_verified": False}, "未按冻结 camera_sweeps manifest 复核"),
                       ({"camera_sweep_n_missing": 1}, "camera_sweeps manifest 有 1 个缺失文件"),
                       ({"camera_sweep_rollup_committed": False}, "camera_sweeps rollup 未回填提交"),
                       ({"camera_sweeps_match_index": False}, "camera_sweeps 与 hc_sensor_index"),
                       ({"image_scope": "keyframes"}, "只覆盖部分相机帧")):
        bad = json.loads(json.dumps(obs))
        bad["ad_hardcase"].update(patch)
        assert any(msg in e for e in check_golden(contract, bad)), patch
    bad = json.loads(json.dumps(obs))
    bad["ad_hardcase"]["stages_run"].remove("e_geometry")
    assert any("缺阶段" in e for e in check_golden(contract, bad))
    bad = json.loads(json.dumps(obs))
    bad["ad_hardcase"]["model_chain"] = False
    assert any("完整模型增强链" in e for e in check_golden(contract, bad))
    nofp = json.loads(json.dumps(m["run_result"]))
    del nofp["fingerprints"]["sensor_manifest_fingerprint"], nofp["fingerprints_consistent"]
    assert any("sensor_manifest_fingerprint" in e
               for e in check_golden(contract, extract_observed(nofp, contract, root="/")))


def test_golden_rejects_missing_projection_rows(hardcase_formal_run, tmp_path):
    """真改 Lance 产物：投影整表清空 / 漏掉一个合格标注的投影，正式 golden 都必须失败（不能被空集合放行）。"""
    import lance
    import pyarrow.compute as pc
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    c = _contract()
    m, _ = hardcase_formal_run
    proj = lance.dataset(m["lance_outputs"]["hc_camera_projections"]).to_table()

    def golden_with(tbl, name):
        uri = str(tmp_path / f"{name}.lance")
        lance.write_dataset(tbl, uri)
        rr = json.loads(json.dumps(m["run_result"]))
        rr["lance_outputs"]["hc_camera_projections"] = uri
        return check_golden(c, extract_observed(rr, c, root="/"))

    cover_msg = "投影标注集合 != 全部合格标注"
    assert any(cover_msg in e for e in golden_with(proj.slice(0, 0), "empty"))
    # a_hid_s1 六路都不可见、不是候选：只漏它的投影时，只有覆盖检查能抓住
    errs = golden_with(proj.filter(pc.not_equal(proj["ann_token"], "a_hid_s1")), "drop_one")
    assert len(errs) == 1 and cover_msg in errs[0], errs


def test_baseline_no_model_skips_h_and_vector_query(tmp_path):
    pytest.importorskip("daft")
    m = _run(tmp_path, complete=True, commit_rollup=True, model_chain=False)
    assert "h_embed" not in m["stage_metrics"] and "hc_event_embeddings" not in m["lance_outputs"]
    assert m["summary"]["n_events"] == 1 and m["summary"]["n_regression_clips"] == 1


def test_params_default_thresholds():
    p = HardcaseParams()
    assert (p.near_m, p.turn_yaw_rate_rad_s, p.approach_min_delta_m, p.max_sensor_dt_ms, p.scene_rule) == (
        8.0, 0.1, 0.1, 100.0, "turn_or_intersection")
    assert len(p.sensor_channels) == 12 and len(p.geometry_channels) == 7


def test_precision_at_k_requires_full_labels():
    from scripts.validation.ad_hardcase_precision_at_k import precision_recall
    rows = [{"query_name": "q", "rank": i, "relevant": rel} for i, rel in enumerate([True, False, True, True], 1)]
    r = precision_recall(rows, [2, 4])["q"]
    assert (r["precision@2"], r["recall@2"], r["precision@4"], r["recall@4"]) == (0.5, round(1 / 3, 4), 0.75, 1.0)
    rows[1]["relevant"] = None
    with pytest.raises(ValueError, match="未标注"):
        precision_recall(rows, [2])


def test_deterministic_topk_breaks_ties_by_ann_token(tmp_path):
    lance = pytest.importorskip("lance")
    import pyarrow as pa
    from runner.ad_hardcase import _deterministic_topk
    from runner.vector_index import build_vector_index
    v1, v2 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    rows = [("e", v2), ("c", v1), ("a", v1), ("d", v2), ("b", v1)]           # a/b/c 与查询完全同向，并列第一
    tbl = pa.table({"ann_token": [r[0] for r in rows], "sample_token": ["s"] * 5, "scene_token": ["x"] * 5,
                    "description": ["t"] * 5,
                    "embedding": pa.array([r[1] for r in rows], type=pa.list_(pa.float32(), 4))})
    uri = str(tmp_path / "emb.lance")
    lance.write_dataset(tbl, uri)
    vi = build_vector_index(uri, "embedding")
    got = [h["ann_token"] for h in _deterministic_topk(uri, v1, 2, 5, vi["num_partitions"])]
    assert got == ["a", "b"]                                               # 并列组完整取到后按 ann_token 截断
    assert [h["ann_token"] for h in _deterministic_topk(uri, v1, 4, 5, vi["num_partitions"])] == ["a", "b", "c", "d"]
