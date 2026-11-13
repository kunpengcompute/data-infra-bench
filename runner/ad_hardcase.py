"""AD 多传感器危险场景挖掘 pipeline（pipeline_ad_hardcase_nuscenes），按设计文档 A–I 九阶段实现。

算子范围只限 Lance / Daft / Ray / LAS 算子（registry.OPERATOR_CATALOG）：

  A 读入、标准化   Daft 读冻结输入 manifest（范围内 12 路关键帧传感器文件）+ 窄列；Lance 统一存储
  B 构建传感器索引 Daft 扫 nuScenes 关系表（sample_data⋈calibrated_sensor⋈sensor⋈ego_pose，含 sweeps）
                   → 以相对路径 filename 为唯一键的 Lance 索引（口径同 scripts/data/build_nusc_index_lance.py）
  C 数据关联       LAS ad_index_lookup_join（Daft left-join 索引）→ ad_index_json/index_status；
                   以同 sample 的 LIDAR_TOP 关键帧为基准算各传感器时差 sensor_dt_ms
  D 质量过滤       Daft 原生：必需字段/时间戳/索引状态/时差阈值；按 sample_data_token 查重去重；
                   文件健康小 UDF；sample 七路完整性；标注按 ann_token 去重 + 质量状态
  E 几何关联       原生：距离/方位/自车偏航角速度；batch UDF：3D 框→6 路相机投影、按 sample 读一次
                   LIDAR 统计框内点数/最近点距离（+ lidarseg 逐点语义）、自车位置∈路口多边形（map-expansion）
  F 候选规则       Daft 原生：行人/骑行者 + 距离阈值 + 至少一路相机可见 + 转弯/路口场景条件
  G 连续帧趋势     Daft 原生 join（instance_token + sample.prev）+ 列式减法 → approaching 事件
  H 向量化与落盘   独立描述 UDF（模板）→ LAS vectorize_mapper 真句向量 → Lance（描述/Embedding 分别计时）
  I 查询与回归集   Lance 向量索引 + Top-K 检索、标签过滤、场景统计、回归 clip manifest（LAS anti_join 增量）

每阶段落 Lance 再由下游回读（与湖上真实分层落表一致，阶段耗时互不重叠）。`--no-model` 跑
"无模型的几何+索引基线"（跳过 H 与 I 的向量检索），否则为"完整模型增强链"。

输入冻结：scene 范围只取已提交的分档清单（configs/ad_hardcase_scene_tiers.json）；范围内传感器
文件由 scripts/data/freeze_ad_hardcase_sensors.py 冻结为 manifest（路径/字节/sha256 + rollup），
它同时就是 A 阶段的输入 manifest；每次运行在计时窗口外按 manifest 复核，rollup 进 input_fingerprint。
几何口径与 nuScenes devkit 一致，oracle 见 scripts/validation/check_ad_hardcase_oracle.py。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---- 业务参数（结果 JSON 原样记录；改阈值 = 新口径，不与旧结果混比）----

# I 阶段查询：(名称, 检索文本, 标签过滤条件)。文本对应文档示例"夜间路口行人""右转自行车"；
# 标签过滤在 hc_event_descriptions 上用 Daft 原生表达式执行，与向量 Top-K 结果交叉核对（tag_match）。
DEFAULT_QUERIES = (
    ("night_intersection_pedestrian", "pedestrian close to the ego vehicle at night at an intersection",
     (("vru_class", "pedestrian"), ("tag_night", True), ("tag_intersection", True))),
    ("right_turn_cyclist", "cyclist approaching while the ego vehicle is turning right",
     (("vru_class", "cyclist"), ("turn_direction", "right"))),
    ("turning_pedestrian", "pedestrian approaching while the ego vehicle is turning",
     (("vru_class", "pedestrian"), ("tag_turning", True))),
)


@dataclass(frozen=True)
class HardcaseParams:
    near_m: float = 8.0                 # F：VRU 中心到自车（LIDAR_TOP ego_pose）平面距离阈值
    turn_yaw_rate_rad_s: float = 0.1    # E：|自车偏航角速度| > 阈值 → 转弯（约 5.7°/s）
    approach_min_delta_m: float = 0.1   # G：前一帧距离 - 当前距离 > 阈值 → 接近（滤标注抖动）
    max_sensor_dt_ms: float = 100.0     # C/D：传感器与同 sample LIDAR_TOP 关键帧时差上限
    scene_rule: str = "turn_or_intersection"   # F 场景条件：turn_or_intersection / turn / intersection / none
    cameras: tuple[str, ...] = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
                                "CAM_BACK", "CAM_BACK_RIGHT", "CAM_BACK_LEFT")
    lidar_channel: str = "LIDAR_TOP"
    radar_channels: tuple[str, ...] = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
                                       "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
    pedestrian_prefix: str = "human.pedestrian."
    cyclist_categories: tuple[str, ...] = ("vehicle.bicycle", "vehicle.motorcycle")
    rider_attribute: str = "cycle.with_rider"
    embed_model: str = "all-MiniLM-L6-v2"   # H：LAS vectorize_mapper 的本地句向量模型
    embed_dim: int = 384
    topk: int = 10                          # I：每条查询 Top-K
    queries: tuple = DEFAULT_QUERIES

    @property
    def geometry_channels(self) -> tuple[str, ...]:
        """标注几何必需的七路（6 CAM + LIDAR_TOP）：缺任一路该 sample 的标注不进 E。"""
        return (*self.cameras, self.lidar_channel)

    @property
    def sensor_channels(self) -> tuple[str, ...]:
        """A–D 对齐/质检的全部 12 路关键帧（含 RADAR）。"""
        return (*self.cameras, self.lidar_channel, *self.radar_channels)


SCENE_RULES = ("turn_or_intersection", "turn", "intersection", "none")
INDEX_STATUS_ENUM = ("indexed", "unmatched", "missing_file")          # 同 ops.ad_ops.AD_INDEX_STATUS_ENUM
SENSOR_FAILURE_ENUM = ("missing_file", "unmatched", "missing_field", "bad_timestamp",
                       "file_unhealthy", "sync_out_of_range", "duplicate_sample_data")
QUALITY_STATUS_ENUM = ("ok", "incomplete_sample", "no_sensor_support")
LIDAR_READ_FAILURE = "lidar_read_error"           # E 点云读取失败（坏/截断 .bin），路由到 hc_failures
FAILURE_CODE_ENUM = (*QUALITY_STATUS_ENUM[1:], LIDAR_READ_FAILURE)
TREND_STATUS_ENUM = ("approaching", "not_approaching", "no_prev_sample", "no_prev_match")
VRU_CLASS_ENUM = ("pedestrian", "cyclist")
TURN_DIRECTION_ENUM = ("left", "right", "straight", "unknown")
STAGES = ("a_read", "b_index", "c_associate", "d_quality", "e_geometry", "f_rules",
          "g_trend", "h_describe", "h_embed", "i_query", "j_camera")
BASELINE_TABLES = ("hc_sensor_index", "hc_sensor_records", "hc_sensor_failures", "hc_sample_context",
                   "hc_object_frames", "hc_failures", "hc_camera_projections", "hc_lidar_support",
                   "hc_candidates", "hc_trends", "hc_events", "hc_scene_stats", "hc_regression_clips")
MODEL_TABLES = ("hc_event_descriptions", "hc_event_embeddings", "hc_query_results")
OUTPUT_TABLES = BASELINE_TABLES + MODEL_TABLES
# I 查询与回归集的产物。v1（pipeline_ad_hardcase_nuscenes@v1）默认 inline 运行 I；
# 显式候选 pipeline_ad_hardcase_core@v1 跑 A–H（+J）不跑 I，I 由独立候选 pipeline_ad_hardcase_query@v1 读核心产出完成。
STAGE_I_TABLES = ("hc_scene_stats", "hc_regression_clips", "hc_query_results")
V1_PIPELINE_ID = "pipeline_ad_hardcase_nuscenes"
CORE_PIPELINE_ID = "pipeline_ad_hardcase_core"
_WORK_TABLES = ("a_inputs", "c_files", "c_joined", "c_records_f", "d_sensor_ok", "d_annotations", "e_intersection_hits",
                "e_vis", "clip_checkpoint")
DEFAULT_SCOPE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ad_hardcase_scene_tiers.json"
SENSOR_MANIFEST_DIR = "sensor_manifests"     # <tables_dir>/sensor_manifests/<tier>.{jsonl,json}
MAP_TABLE = "map_intersection"
# Ray 下每张阶段表落盘后都用 Lance 合并碎片：Daft 在 Ray 上 join/重分区后每个输出分区由上游若干小块拼成，
# write_lance 每块写一个文件 → P 个分区写出 P² 个分片；下游读回再 join，分片数逐级翻（×85 规模实测
# C 阶段 108 片 → D 阶段 d_sensor_ok 20 万行 11644 片 → benchmark主机 all 档单 worker 800GB+ OOM；×5 规模 I 阶段
# 一个 255 行的 join 28s）。用 Daft into_partitions 收拢本身又是同类 shuffle（实测 412k 行要 1170s），
# 故改为写完后在 Lance 层 compact_files（Rust，不经 Ray shuffle）。按设计就小的表（全量 trainval 也在万行级
# 以下）合成 1 片；其余合到 --partitions 片，缺省 = Ray 集群 CPU 数。native 无此问题（同表 1~20 片），不动。
_SMALL_TABLES = frozenset({"hc_sample_context", "e_intersection_hits", "hc_candidates", "hc_trends", "hc_events",
                           "hc_event_descriptions", "hc_event_embeddings", "hc_scene_stats",
                           "hc_regression_clips", "hc_query_results", "clip_checkpoint"})


# ============================================================================
# 纯几何（NumPy，批量向量化；与 devkit Box/view_points/box_in_image/points_in_box 同口径）
# 小矩阵（3×3/3×8）一律 einsum 不走 `@`：`@` 会派发到 OpenBLAS，其线程池在调用后自旋，
# 本地主机 perf 实测占进程 CPU 采样 76%，会把 Rust 占比归因整个淹掉。
# ============================================================================
def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(N,4) 四元数 [w,x,y,z] → (N,3,3) 旋转矩阵（先归一化，同 pyquaternion）。"""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - z * w)
    r[:, 0, 2] = 2 * (x * z + y * w)
    r[:, 1, 0] = 2 * (x * y + z * w)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - x * w)
    r[:, 2, 0] = 2 * (x * z - y * w)
    r[:, 2, 1] = 2 * (y * z + x * w)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r


_CORNER_SIGNS = np.array([
    [1, 1, 1, 1, -1, -1, -1, -1],      # x（length 方向）
    [1, -1, -1, 1, 1, -1, -1, 1],      # y（width 方向）
    [1, 1, -1, -1, 1, 1, -1, -1],      # z（height 方向）
], dtype=np.float64)


def boxes_to_sensor(center: np.ndarray, wlh: np.ndarray, box_q: np.ndarray,
                    ego_t: np.ndarray, ego_q: np.ndarray,
                    cs_t: np.ndarray, cs_q: np.ndarray) -> np.ndarray:
    """global 坐标的 3D 框 → 传感器坐标的 8 角点 (N,3,8)。

    顺序同 devkit get_sample_data：translate(-ego_t) → rotate(ego_q⁻¹) → translate(-cs_t) → rotate(cs_q⁻¹)，
    再按 Box.corners() 的角点次序展开（wlh = nuScenes size 字段 [width, length, height]）。
    """
    r_ego_t = np.transpose(quat_to_rotmat(ego_q), (0, 2, 1))
    r_cs_t = np.transpose(quat_to_rotmat(cs_q), (0, 2, 1))
    c = np.einsum("nij,nj->ni", r_ego_t, np.asarray(center, np.float64) - np.asarray(ego_t, np.float64))
    c = np.einsum("nij,nj->ni", r_cs_t, c - np.asarray(cs_t, np.float64))
    rot = np.einsum("nij,njk->nik", r_cs_t, np.einsum("nij,njk->nik", r_ego_t, quat_to_rotmat(box_q)))
    wlh = np.asarray(wlh, np.float64).reshape(-1, 3)
    half = np.stack([wlh[:, 1], wlh[:, 0], wlh[:, 2]], axis=1)[:, :, None] / 2.0   # (l, w, h)/2
    local = half * _CORNER_SIGNS[None, :, :]
    return np.einsum("nij,njk->nik", rot, local) + c[:, :, None]


def camera_visibility(corners: np.ndarray, intrinsic: np.ndarray,
                      width: np.ndarray, height: np.ndarray) -> dict[str, np.ndarray]:
    """相机坐标角点 (N,3,8) → devkit box_in_image(vis_level=ANY) 判定 + 2D 外接框。

    devkit 1.2.0 原式：visible = 任一角点满足 0<u<W 且 0<v<H 且 z>1，**且 8 个角点全部 z>0.1**
    （in_front = all）。大目标一半角点在相机后方时 devkit 判不可见，这里同口径。
    bbox 取 z>0.1 的角点投影并裁到图像（只要有角点在前方就给出，便于下游复核）。
    """
    k = np.asarray(intrinsic, np.float64).reshape(-1, 3, 3)
    w = np.asarray(width, np.float64)[:, None]
    h = np.asarray(height, np.float64)[:, None]
    proj = np.einsum("nij,njk->nik", k, corners)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = proj[:, 0, :] / proj[:, 2, :]
        v = proj[:, 1, :] / proj[:, 2, :]
    z = corners[:, 2, :]
    in_img = (u > 0) & (u < w) & (v < h) & (v > 0) & (z > 1)
    front = z > 0.1
    any_front = front.any(axis=1)
    # 全部角点在相机后方 → bbox 为 null（NaN）。用 ±inf 哨兵代替 nanmin：后者对全 NaN 行发 RuntimeWarning，
    # 而 warnings.catch_warnings 在 Daft 多线程 UDF 里不线程安全、压不住。
    uc, vc = np.clip(u, 0, w), np.clip(v, 0, h)
    x0 = np.where(any_front, np.where(front, uc, np.inf).min(axis=1), np.nan)
    x1 = np.where(any_front, np.where(front, uc, -np.inf).max(axis=1), np.nan)
    y0 = np.where(any_front, np.where(front, vc, np.inf).min(axis=1), np.nan)
    y1 = np.where(any_front, np.where(front, vc, -np.inf).max(axis=1), np.nan)
    all_front = front.all(axis=1)
    return {"visible": in_img.any(axis=1) & all_front, "in_front": all_front,
            "n_corners_in_image": in_img.sum(axis=1).astype(np.int64),
            "bbox_x0": x0, "bbox_y0": y0, "bbox_x1": x1, "bbox_y1": y1}


def points_in_box_count(points: np.ndarray, corners: np.ndarray) -> int:
    """devkit points_in_box(wlh_factor=1) 的计数版：points (3,M)，corners (3,8) 同坐标系。"""
    p1 = corners[:, 0]
    i, j, k = corners[:, 4] - p1, corners[:, 1] - p1, corners[:, 3] - p1
    v = points - p1.reshape(-1, 1)
    iv, jv, kv = (np.einsum("i,ij->j", a, v) for a in (i, j, k))
    ii, jj, kk = ((a * a).sum() for a in (i, j, k))
    m = ((0 <= iv) & (iv <= ii) & (0 <= jv) & (jv <= jj) & (0 <= kv) & (kv <= kk))
    return int(m.sum())



def points_in_box_mask(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """devkit points_in_box(wlh_factor=1) 的布尔掩码版：points (3,M)，corners (3,8) 同坐标系。"""
    p1 = corners[:, 0]
    i, j, k = corners[:, 4] - p1, corners[:, 1] - p1, corners[:, 3] - p1
    v = points - p1.reshape(-1, 1)
    iv, jv, kv = (np.einsum("i,ij->j", a, v) for a in (i, j, k))
    ii, jj, kk = ((a * a).sum() for a in (i, j, k))
    return (0 <= iv) & (iv <= ii) & (0 <= jv) & (jv <= jj) & (0 <= kv) & (kv <= kk)


def read_lidar_points(path: str) -> np.ndarray:
    """nuScenes LIDAR_TOP .bin（float32 × 5：x,y,z,intensity,ring）→ (3,M) xyz（同 devkit LidarPointCloud）。"""
    scan = np.fromfile(path, dtype=np.float32)
    if scan.size == 0 or scan.size % 5:
        raise ValueError(f"非法 nuScenes 点云（{scan.size} 个 float32，不是 5 的倍数）: {path}")
    return scan.reshape(-1, 5)[:, :3].T


def read_lidarseg_labels(path: str, n_points: int) -> np.ndarray:
    """nuScenes-lidarseg .bin（uint8 × 点数，逐点类别 index）；点数对不上即判坏文件。"""
    labels = np.fromfile(path, dtype=np.uint8)
    if labels.size != n_points:
        raise ValueError(f"lidarseg 标签数 {labels.size} != 点云点数 {n_points}: {path}")
    return labels


def point_in_polygon(x: float, y: float, xs: list[float], ys: list[float],
                     hole_xs: list[list[float]] | None = None, hole_ys: list[list[float]] | None = None) -> bool:
    """射线法：点在外环内且不在任一内洞内（map-expansion 多边形，坐标同 ego_pose global 系）。"""
    def inside(px: np.ndarray, py: np.ndarray) -> bool:
        if px.size < 3:
            return False
        qx, qy = np.roll(px, -1), np.roll(py, -1)
        crosses = ((py > y) != (qy > y)) & (x < (qx - px) * (y - py) / np.where(qy != py, qy - py, np.inf) + px)
        return bool(np.count_nonzero(crosses) % 2)

    if not inside(np.asarray(xs, np.float64), np.asarray(ys, np.float64)):
        return False
    for hx, hy in zip(hole_xs or [], hole_ys or []):
        if inside(np.asarray(hx, np.float64), np.asarray(hy, np.float64)):
            return False
    return True


def _direction_word(bearing_deg: float) -> str:
    b = float(bearing_deg)
    if abs(b) <= 30:
        return "ahead"
    if abs(b) >= 150:
        return "behind"
    return "to the left" if b > 0 else "to the right"


def describe_event(row: dict[str, Any]) -> str:
    """H 阶段关键帧描述（模板，英文以匹配英文句向量模型），如文档示例"夜间、路口、自车右转、近距离行人"。"""
    desc = (row.get("scene_description") or "").lower()
    parts = ["night" if "night" in desc else "daytime",
             "rain" if "rain" in desc else "no rain",
             "at an intersection" if row.get("ego_in_intersection") else "not at an intersection"]
    turn = row.get("turn_direction")
    parts.append(f"ego vehicle turning {turn}" if row.get("is_turning") and turn in ("left", "right")
                 else "ego vehicle driving straight")
    rate = row.get("approach_rate_mps")
    parts.append(f"{row.get('vru_class')} {float(row.get('dist_m') or 0):.1f} m "
                 f"{_direction_word(row.get('bearing_deg') or 0)} approaching"
                 + (f" at {float(rate):.1f} m/s" if rate is not None else ""))
    cams = row.get("visible_cams") or []
    if cams:
        parts.append("visible in " + " ".join(cams))
    return ", ".join(parts)


# ============================================================================
# 输入冻结：已提交的 scene 分档 + 传感器文件 manifest（纯 pyarrow/hashlib，不 import daft）
# ============================================================================
def _names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def load_tier(scope_config: str | Path, version: str, tier: str) -> dict[str, Any]:
    """从已提交的分档清单取 (version, tier) → {names, names_sha256, 两个 rollup}；清单自身 sha 不符即拒绝。"""
    cfg = json.loads(Path(scope_config).read_text(encoding="utf-8"))
    tiers = (cfg.get("datasets", {}).get(version) or {}).get("tiers") or {}
    if tier not in tiers:
        raise ValueError(f"{scope_config} 没有 {version} 的分档 {tier!r}（已有：{sorted(tiers)}）；"
                         f"正式范围只能取已提交清单")
    t = tiers[tier]
    names = list(t["scene_names"])
    if len(set(names)) != len(names) or _names_sha256(names) != t["names_sha256"]:
        raise ValueError(f"{scope_config} 分档 {version}/{tier} 的 scene 清单与 names_sha256 不符（被改动？）")
    return {"tier": tier, "names": names, "names_sha256": t["names_sha256"],
            "sensor_rollup_sha256": t.get("sensor_rollup_sha256"),
            "camera_sweeps_rollup_sha256": t.get("camera_sweeps_rollup_sha256")}


def resolve_scene_tokens(tables_dir: Path, names: list[str]) -> list[str]:
    """scene.name → token（保持清单顺序）；清单里任一名字不在表里即失败，不静默缩小范围。"""
    import lance
    rows = lance.dataset(str(tables_dir / "scene.lance")).to_table(columns=["token", "name"]).to_pylist()
    by_name = {r["name"]: r["token"] for r in rows}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"分档里 {len(missing)} 个 scene 不在 {tables_dir}/scene.lance：{missing[:10]}")
    return [by_name[n] for n in names]


def scope_sensor_files(tables_dir: Path, scene_tokens: list[str], params: HardcaseParams) -> list[tuple[str, str]]:
    """范围内 12 路关键帧（6 CAM + LIDAR_TOP + 5 RADAR）的 (filename, channel)，按 filename 排序 = A 阶段输入 manifest。

    逐 sample 强制七路关键帧齐全且各恰 1 条：缺某路 metadata 记录不会出现在文件清单里（也就不会被当成
    "缺文件"），候选会悄悄只用剩下的相机——所以这里直接失败，不静默缩小相机集合。
    """
    import lance
    import pyarrow as pa
    import pyarrow.compute as pc

    def t(name, cols):
        return lance.dataset(str(tables_dir / f"{name}.lance")).to_table(columns=cols)

    samp = t("sample", ["token", "scene_token"])
    in_scope = samp.filter(pc.is_in(samp["scene_token"], value_set=pa.array(scene_tokens)))["token"]
    sd = t("sample_data", ["sample_token", "calibrated_sensor_token", "filename", "is_key_frame", "json_row"])
    sd = sd.filter(pc.and_(sd["is_key_frame"], pc.is_in(sd["sample_token"], value_set=in_scope)))
    cs = t("calibrated_sensor", ["token", "sensor_token"]).rename_columns(["calibrated_sensor_token", "sensor_token"])
    sen = t("sensor", ["token", "channel"]).rename_columns(["sensor_token", "channel"])
    j = sd.join(cs, "calibrated_sensor_token").join(sen, "sensor_token")
    required = list(params.sensor_channels)
    j = j.filter(pc.is_in(j["channel"], value_set=pa.array(required)))
    have: dict[tuple[str, str], int] = {}
    for st, ch in zip(j["sample_token"].to_pylist(), j["channel"].to_pylist()):
        have[(st, ch)] = have.get((st, ch), 0) + 1
    bad = [(st, ch, have.get((st, ch), 0)) for st in in_scope.to_pylist() for ch in required
           if have.get((st, ch), 0) != 1]
    if bad:
        raise ValueError(f"{len(bad)} 个 (sample, 通道) 关键帧不是恰 1 条（要求每个 sample 齐 {required}）："
                         f"{bad[:10]}")
    # 同一文件被两条范围内关键帧记录引用时只冻结一次（与 B 索引同口径：源 JSON 顺序首次出现）
    first: dict[str, tuple[int, str]] = {}
    for fn, ch, row in zip(j["filename"].to_pylist(), j["channel"].to_pylist(), j["json_row"].to_pylist()):
        if fn not in first or row < first[fn][0]:
            first[fn] = (row, ch)
    return sorted((fn, ch) for fn, (_, ch) in first.items())


def scope_camera_sweep_files(tables_dir: Path, scene_tokens: list[str]) -> list[tuple[str, str]]:
    """范围内相机非关键帧（sweeps）的 (filename, channel)，按 filename 排序 = J 全帧在关键帧之外要读的文件。

    与 B 索引同口径：sweep 记录的 sample_token 落在范围内才算；同一文件多条记录按源 JSON 顺序保留首次出现。
    """
    import lance
    import pyarrow as pa
    import pyarrow.compute as pc

    def t(name, cols):
        return lance.dataset(str(tables_dir / f"{name}.lance")).to_table(columns=cols)

    samp = t("sample", ["token", "scene_token"])
    in_scope = samp.filter(pc.is_in(samp["scene_token"], value_set=pa.array(scene_tokens)))["token"]
    sd = t("sample_data", ["sample_token", "calibrated_sensor_token", "filename", "is_key_frame", "json_row"])
    sd = sd.filter(pc.and_(pc.invert(sd["is_key_frame"]), pc.is_in(sd["sample_token"], value_set=in_scope)))
    cs = t("calibrated_sensor", ["token", "sensor_token"]).rename_columns(["calibrated_sensor_token", "sensor_token"])
    sen = t("sensor", ["token", "channel", "modality"]).rename_columns(["sensor_token", "channel", "modality"])
    j = sd.join(cs, "calibrated_sensor_token").join(sen, "sensor_token")
    j = j.filter(pc.equal(j["modality"], "camera"))
    first: dict[str, tuple[int, str]] = {}
    for fn, ch, row in zip(j["filename"].to_pylist(), j["channel"].to_pylist(), j["json_row"].to_pylist()):
        if fn not in first or row < first[fn][0]:
            first[fn] = (row, ch)
    return sorted((fn, ch) for fn, (_, ch) in first.items())


def _hash_file(path: str) -> tuple[int | None, str | None]:
    try:
        h = hashlib.sha256()
        n = 0
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
                n += len(chunk)
        return n, h.hexdigest()
    except FileNotFoundError:
        return None, None


def build_sensor_manifest(nusc_root: str, files: list[tuple[str, str]], workers: int = 16) -> list[dict[str, Any]]:
    """逐文件 (相对路径, channel, 字节数, sha256)；缺文件记 bytes/sha256=None（由调用方决定是否允许）。"""
    from concurrent.futures import ThreadPoolExecutor
    root = nusc_root.rstrip("/")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:     # hashlib 释放 GIL，线程即可并行
        res = list(ex.map(lambda fc: _hash_file(f"{root}/{fc[0]}"), files))
    return [{"path": f, "channel": c, "bytes": n, "sha256": h} for (f, c), (n, h) in zip(files, res)]


def sensor_rollup(rows: list[dict[str, Any]]) -> str:
    """manifest 逻辑 rollup：按路径排序的 "path\tbytes\tsha256" 行 → sha256（缺文件记 "-"）。"""
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["path"]):
        h.update(f"{r['path']}\t{'-' if r['bytes'] is None else r['bytes']}\t{r['sha256'] or '-'}\n".encode())
    return h.hexdigest()


def sensor_manifest_paths(tables_dir: Path, tier: str) -> tuple[Path, Path]:
    d = tables_dir / SENSOR_MANIFEST_DIR
    return d / f"{tier}.jsonl", d / f"{tier}.json"


def camera_sweep_manifest_paths(tables_dir: Path, tier: str) -> tuple[Path, Path]:
    d = tables_dir / SENSOR_MANIFEST_DIR
    return d / f"{tier}.camera_sweeps.jsonl", d / f"{tier}.camera_sweeps.json"


def verify_sensor_manifest(tables_dir: Path, nusc_root: str, tier: dict[str, Any], scene_tokens: list[str],
                           params: HardcaseParams, metadata_fingerprint: str | None,
                           mode: str = "sha", workers: int = 16) -> dict[str, Any]:
    """按冻结的 sensor manifest 复核本次实际要碰的传感器文件；任何不符直接失败（计时窗口外调用）。

    1) manifest 自洽：jsonl 重算 rollup == 摘要 rollup；分档里已提交 rollup 时还须相等
    2) 元数据未变：冻结时的 metadata 指纹 == 当前表指纹；manifest 路径集 == 当前范围的关键帧文件集
    3) 文件未变：mode=sha 逐文件重算 sha256（默认，证据档）；mode=size 只比字节数（快速档）
    """
    return _verify_frozen_files(sensor_manifest_paths(tables_dir, tier["tier"]), nusc_root, tier,
                                tier.get("sensor_rollup_sha256"),
                                lambda: scope_sensor_files(tables_dir, scene_tokens, params),
                                metadata_fingerprint, "关键帧", mode, workers)


def verify_camera_sweep_manifest(tables_dir: Path, nusc_root: str, tier: dict[str, Any], scene_tokens: list[str],
                                 metadata_fingerprint: str | None, mode: str = "sha",
                                 workers: int = 16) -> dict[str, Any]:
    """J 全帧的第二份冻结：相机 sweeps 按同样三条规则复核；关键帧清单和它的 rollup 不受影响。"""
    return _verify_frozen_files(camera_sweep_manifest_paths(tables_dir, tier["tier"]), nusc_root, tier,
                                tier.get("camera_sweeps_rollup_sha256"),
                                lambda: scope_camera_sweep_files(tables_dir, scene_tokens),
                                metadata_fingerprint, "相机 sweeps", mode, workers)


def _verify_frozen_files(paths: tuple[Path, Path], nusc_root: str, tier: dict[str, Any], committed: str | None,
                         want_files: Any, metadata_fingerprint: str | None, label: str,
                         mode: str, workers: int) -> dict[str, Any]:
    if mode not in ("sha", "size"):
        raise ValueError(f"verify mode 只能是 sha/size：{mode!r}")
    t0 = time.perf_counter()
    jpath, spath = paths
    if not jpath.is_file() or not spath.is_file():
        raise FileNotFoundError(f"缺 sensor manifest {jpath}；先跑 scripts/data/freeze_ad_hardcase_sensors.py "
                                f"--tier {tier['tier']}")
    summ = json.loads(spath.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in jpath.read_text(encoding="utf-8").splitlines() if x.strip()]
    rollup = sensor_rollup(rows)
    if rollup != summ.get("rollup_sha256"):
        raise ValueError(f"{jpath} 重算 rollup {rollup[:12]} != 摘要 {str(summ.get('rollup_sha256'))[:12]}（manifest 被改动）")
    if committed and committed != rollup:
        raise ValueError(f"sensor manifest rollup {rollup[:12]} != 已提交 {committed[:12]}（{tier['tier']}），"
                         f"本机传感器文件与冻结口径不一致")
    if summ.get("metadata_fingerprint") != metadata_fingerprint or summ.get("names_sha256") != tier["names_sha256"]:
        raise ValueError("sensor manifest 冻结时的 metadata/scene 清单与本次不同；重新冻结")
    want = want_files()
    if [(r["path"], r["channel"]) for r in sorted(rows, key=lambda r: r["path"])] != want:
        raise ValueError(f"sensor manifest 文件集({len(rows)}) != 当前范围{label}文件集({len(want)})")
    root = nusc_root.rstrip("/")
    if mode == "sha":
        now = build_sensor_manifest(nusc_root, want, workers)
    else:
        now = []
        for f, c in want:
            try:
                n = os.stat(f"{root}/{f}").st_size
            except FileNotFoundError:
                n = None
            now.append({"path": f, "channel": c, "bytes": n})
    ref = {r["path"]: r for r in rows}
    bad = [r["path"] for r in now if r["bytes"] != ref[r["path"]]["bytes"]
           or (mode == "sha" and r["sha256"] != ref[r["path"]]["sha256"])]
    if bad:
        raise ValueError(f"{len(bad)} 个传感器文件与冻结 manifest 不符（{mode}）：{bad[:10]}")
    n_missing = sum(1 for r in rows if r["bytes"] is None)
    # formal = 可作正式证据：零缺失 + rollup 已回填提交。--allow-missing 冻结 / 未回填只算机制诊断（golden 拒收）
    return {"tier": tier["tier"], "mode": mode, "verified": True, "n_files": len(rows),
            "total_bytes": int(sum(r["bytes"] or 0 for r in rows)),
            "n_missing": n_missing, "rollup_sha256": rollup, "rollup_committed": bool(committed),
            "formal": n_missing == 0 and bool(committed),
            "verify_s": round(time.perf_counter() - t0, 3)}


# ============================================================================
# Daft UDF（几何/文件/模型这几处；其余全是原生表达式）
# ============================================================================
def _np(series) -> np.ndarray:
    return series.to_arrow().to_numpy(zero_copy_only=False)


_BOX = ("tx", "ty", "tz", "w", "l", "h", "qw", "qx", "qy", "qz")
_EGO = ("e_tx", "e_ty", "e_tz", "e_qw", "e_qx", "e_qy", "e_qz")
_CAL = ("c_tx", "c_ty", "c_tz", "c_qw", "c_qx", "c_qy", "c_qz")
_POSE_ARGS = _BOX + _EGO + _CAL


def _make_udfs(vru_labels: frozenset[int]):
    import daft
    import pyarrow as pa
    from daft import DataType

    health_dtype = DataType.struct({"file_bytes": DataType.int64(), "healthy": DataType.bool(),
                                    "health_reason": DataType.string()})

    @daft.func.batch(return_dtype=health_dtype)
    def file_health(path, channel, manifest_bytes):
        """D：文件健康（存在/字节数与冻结 manifest 一致/非空/格式头或长度合法），只读文件头几个字节。"""
        out_b, out_ok, out_r = [], [], []
        for p, ch, mb in zip(path.to_pylist(), channel.to_pylist(), manifest_bytes.to_pylist()):
            try:
                n = os.stat(p).st_size
            except (FileNotFoundError, TypeError):
                out_b.append(None); out_ok.append(False); out_r.append("missing")
                continue
            reason = None
            if n == 0:
                reason = "empty"
            elif mb is not None and n != mb:
                reason = "size_mismatch"
            elif ch == "LIDAR_TOP" and n % 20:
                reason = "bad_lidar_size"
            else:
                with open(p, "rb") as f:
                    head = f.read(6)
                if str(ch).startswith("CAM_") and not head.startswith(b"\xff\xd8"):
                    reason = "bad_jpeg_header"
                elif str(ch).startswith("RADAR_") and not head.startswith(b"# .PCD"):
                    reason = "bad_pcd_header"
            out_b.append(n); out_ok.append(reason is None); out_r.append(reason)
        return pa.StructArray.from_arrays(
            [pa.array(out_b, pa.int64()), pa.array(out_ok, pa.bool_()), pa.array(out_r, pa.string())],
            names=["file_bytes", "healthy", "health_reason"])

    proj_dtype = DataType.struct({
        "visible": DataType.bool(), "in_front": DataType.bool(),
        "n_corners_in_image": DataType.int64(),
        "bbox_x0": DataType.float64(), "bbox_y0": DataType.float64(),
        "bbox_x1": DataType.float64(), "bbox_y1": DataType.float64()})

    @daft.func.batch(return_dtype=proj_dtype)
    def box_camera_projection(tx, ty, tz, w, l, h, qw, qx, qy, qz,
                              etx, ety, etz, eqw, eqx, eqy, eqz,
                              ctx, cty, ctz, cqw, cqx, cqy, cqz,
                              intrinsic, width, height):
        """E：3D 框 → 相机（devkit get_sample_data + box_in_image(ANY) 口径）。"""
        if len(tx) == 0:
            return pa.array([], type=proj_dtype.to_arrow_dtype())
        st = lambda *cols: np.stack([_np(c) for c in cols], axis=1)  # noqa: E731
        corners = boxes_to_sensor(st(tx, ty, tz), st(w, l, h), st(qw, qx, qy, qz),
                                  st(etx, ety, etz), st(eqw, eqx, eqy, eqz),
                                  st(ctx, cty, ctz), st(cqw, cqx, cqy, cqz))
        res = camera_visibility(corners, np.asarray(intrinsic.to_pylist(), dtype=np.float64),
                                _np(width), _np(height))
        arrs = [pa.array(a, mask=np.isnan(a)) if a.dtype.kind == "f" else pa.array(a) for a in res.values()]
        return pa.StructArray.from_arrays(arrs, names=list(res))

    lidar_item = DataType.struct({
        "ann_token": DataType.string(), "lidar_pts_in_box": DataType.int64(),
        "nearest_pt_range_m": DataType.float64(), "lidarseg_vru_pts_in_box": DataType.int64(),
        "lidar_n_points": DataType.int64(), "lidar_read_error": DataType.string()})
    lidar_dtype = DataType.list(lidar_item)

    @daft.func.batch(return_dtype=lidar_dtype)
    def lidar_box_stats(lidar_path, lidarseg_path, etx, ety, etz, eqw, eqx, eqy, eqz,
                        ctx, cty, ctz, cqw, cqx, cqy, cqz, boxes):
        """E：每行 = 一个 sample（该 sample 全部合格标注框打包成 list<struct>），LIDAR 只读一次。

        每框：框内点数（devkit points_in_box）、框内点到传感器的最近平面距离、lidarseg 中 VRU 类别点数。
        坏点云/坏 lidarseg 逐 sample 隔离：该 sample 各框记 lidar_read_error，不炸批。
        """
        out = []
        ego = np.stack([_np(c) for c in (etx, ety, etz, eqw, eqx, eqy, eqz)], axis=1)
        cal = np.stack([_np(c) for c in (ctx, cty, ctz, cqw, cqx, cqy, cqz)], axis=1)
        for i, (lp, sp, bx) in enumerate(zip(lidar_path.to_pylist(), lidarseg_path.to_pylist(), boxes.to_pylist())):
            bx = bx or []
            rows = []
            try:
                pts = read_lidar_points(lp)
                labels = read_lidarseg_labels(sp, pts.shape[1]) if sp else None
                err = None
            except Exception as exc:  # noqa: BLE001 — 坏点云逐 sample 隔离，记错不炸批
                pts, labels, err = None, None, f"{type(exc).__name__}: {exc}"
            if err is None and bx:
                n = len(bx)
                f = lambda *ks: np.array([[b[k] for k in ks] for b in bx], np.float64)  # noqa: E731
                corners = boxes_to_sensor(f("tx", "ty", "tz"), f("w", "l", "h"), f("qw", "qx", "qy", "qz"),
                                          np.repeat(ego[i:i + 1, :3], n, 0), np.repeat(ego[i:i + 1, 3:], n, 0),
                                          np.repeat(cal[i:i + 1, :3], n, 0), np.repeat(cal[i:i + 1, 3:], n, 0))
                # 每帧按 x 排一次序：框是角点的凸包，框内点的 x 必在角点 x 范围内（含边界），
                # 故只对该 x 区间的点做 devkit 精确判定——结果与全量判定逐点相同，代价从 O(框×点) 降到 O(点·log点)
                order = np.argsort(pts[0], kind="stable")
                xs_sorted = pts[0][order]
                rng = np.sqrt(pts[0] ** 2 + pts[1] ** 2)
                for b, c in zip(bx, corners):
                    # 区间两端各放宽 1mm：防 float32 点坐标与 float64 角点比较时的舍入把边界点漏掉（精确判定兜底）
                    lo = np.searchsorted(xs_sorted, c[0].min() - 1e-3, side="left")
                    hi = np.searchsorted(xs_sorted, c[0].max() + 1e-3, side="right")
                    idx = order[lo:hi]
                    m = points_in_box_mask(pts[:, idx], c)
                    sel = idx[m]
                    k = int(sel.size)
                    rows.append({"ann_token": b["ann_token"], "lidar_pts_in_box": k,
                                 "nearest_pt_range_m": float(rng[sel].min()) if k else None,
                                 "lidarseg_vru_pts_in_box": (int(np.isin(labels[sel], list(vru_labels)).sum())
                                                             if labels is not None else None),
                                 "lidar_n_points": int(pts.shape[1]), "lidar_read_error": None})
            else:
                rows = [{"ann_token": b["ann_token"], "lidar_pts_in_box": None, "nearest_pt_range_m": None,
                         "lidarseg_vru_pts_in_box": None, "lidar_n_points": None, "lidar_read_error": err}
                        for b in bx]
            out.append(rows)
        return pa.array(out, type=lidar_dtype.to_arrow_dtype())

    @daft.func.batch(return_dtype=DataType.bool())
    def ego_in_polygon(x, y, xs, ys, hole_xs, hole_ys):
        """E：自车位置 ∈ 路口多边形（只对原生包围盒预筛后的候选对调用）。"""
        return pa.array([point_in_polygon(a, b, c, d, e, f) for a, b, c, d, e, f in zip(
            x.to_pylist(), y.to_pylist(), xs.to_pylist(), ys.to_pylist(),
            hole_xs.to_pylist(), hole_ys.to_pylist())], type=pa.bool_())

    desc_cols = ("vru_class", "dist_m", "bearing_deg", "approach_rate_mps", "is_turning", "turn_direction",
                 "ego_in_intersection", "scene_description", "visible_cams")

    @daft.func.batch(return_dtype=DataType.string())
    def event_description(*cols):
        """H：独立描述 UDF（模板），不和几何、模型推理混在一起。"""
        rows = [dict(zip(desc_cols, vals)) for vals in zip(*[c.to_pylist() for c in cols])]
        return pa.array([describe_event(r) for r in rows], type=pa.string())

    return {"file_health": file_health, "box_camera_projection": box_camera_projection,
            "lidar_box_stats": lidar_box_stats, "ego_in_polygon": ego_in_polygon,
            "event_description": event_description, "desc_cols": desc_cols}


# ============================================================================
# Daft 原生表达式工具
# ============================================================================
def _vec_cols(prefix: str, src: str, names: tuple[str, ...]):
    from daft import col
    return [col(src).get(i).alias(f"{prefix}{n}") for i, n in enumerate(names)]


def _yaw(qw, qx, qy, qz):
    """四元数 → 绕 z 偏航角（rad），原生 arctan2。"""
    return (2.0 * (qw * qz + qx * qy)).arctan2(1.0 - 2.0 * (qy * qy + qz * qz))


def _wrap(a):
    """角度归一到 (-π, π]：atan2(sin a, cos a)，原生。"""
    return a.sin().arctan2(a.cos())


# ============================================================================
# 资源计量：进程树 CPU 秒 + 峰值 RSS（Ray worker 是本进程后代，一并计入）
# ============================================================================
class _Meter:
    def __init__(self, interval_s: float = 0.2):
        try:
            import psutil
            self._ps = psutil
            self._proc = psutil.Process()
        except Exception:  # noqa: BLE001 — 没 psutil 就不计，结果里记 None，不编数
            self._ps = None
        self._peak = 0.0
        self._stop = threading.Event()
        self._interval = interval_s
        self._thread: threading.Thread | None = None

    def _tree(self):
        procs = [self._proc]
        try:
            procs += self._proc.children(recursive=True)
        except self._ps.Error:
            pass
        return procs

    def _rss_mb(self) -> float:
        tot = 0
        for p in self._tree():
            try:
                tot += p.memory_info().rss
            except self._ps.Error:
                pass
        return tot / 2 ** 20

    def cpu_s(self) -> float | None:
        if self._ps is None:
            return None
        tot = 0.0
        for p in self._tree():
            try:
                t = p.cpu_times()
                tot += t.user + t.system
            except self._ps.Error:
                pass
        return tot

    def start(self) -> None:
        if self._ps is None:
            return

        def loop():
            while not self._stop.wait(self._interval):
                self._peak = max(self._peak, self._rss_mb())
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def reset_peak(self) -> None:
        if self._ps is not None:
            self._peak = self._rss_mb()

    def peak_mb(self) -> float | None:
        return None if self._ps is None else round(max(self._peak, self._rss_mb()), 1)

    def stop(self) -> None:
        self._stop.set()


# ============================================================================
# 计划 + 执行
# ============================================================================
@dataclass
class _Ctx:
    tables_dir: Path
    out_dir: Path
    nusc_root: str
    manifest_jsonl: Path
    partitions: int | None
    params: HardcaseParams
    meter: _Meter
    scene_tokens: list[str] = field(default_factory=list)
    is_ray: bool = False
    camera_backend: str = "native"            # native (Daft expressions, default) | numpy (original UDF)
    native_ops: frozenset = frozenset({"assoc", "health", "polygon", "lidar"})   # default: all native
    work_format: str = "parquet"               # parquet (default) | lance (work tables only; outputs/inputs stay Lance)
    image_scope: str = "all"                   # J: all（默认，全部相机帧，sweeps 单独冻结）| keyframes（仅诊断）| none
    camera_sweep_jsonl: Path | None = None    # J 全帧：冻结的相机 sweeps 清单；其它档为 None
    write_partitions: int | None = None       # Ray 下非小表落盘后合并到的分片数（--partitions 优先，缺省 = 集群 CPU 数）
    stage_s: dict[str, float] = field(default_factory=dict)
    stage_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_rows: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    # 只读源表：表名 → 另一次运行的产物 URI（独立 I 候选读核心产出用）；默认空 = 全部表都在本次 out_dir
    source_tables: dict[str, str] = field(default_factory=dict)


def _read(ctx: _Ctx, name: str):
    import daft
    p = ctx.tables_dir / f"{name}.lance"
    if not p.exists():
        raise FileNotFoundError(f"缺 nuScenes 表 {p}；先跑 scripts/data/build_nusc_tables_lance.py")
    return daft.read_lance(str(p))


def _is_work(name: str) -> bool:
    return name in _WORK_TABLES or name.startswith(("e_lidar_", "e_poly_"))


def _work_parquet(ctx: _Ctx, name: str) -> bool:
    """Intermediate work tables may use Daft's native Parquet writer/reader (VOLC_HC_WORK_FORMAT=parquet).
    Output tables, input tables and the cross-run clip_checkpoint always stay Lance."""
    return ctx.work_format == "parquet" and _is_work(name) and name != "clip_checkpoint"


def _uri(ctx: _Ctx, name: str) -> str:
    if name in ctx.source_tables:
        return ctx.source_tables[name]
    sub = "_work" if _is_work(name) else ""
    return str(ctx.out_dir / sub / f"{name}.{'parquet' if _work_parquet(ctx, name) else 'lance'}")


def _write(ctx: _Ctx, df, name: str) -> int:
    import lance
    uri = _uri(ctx, name)
    p = Path(uri)
    if p.exists():
        shutil.rmtree(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if _work_parquet(ctx, name):
        import daft
        df.write_parquet(uri, write_mode="overwrite")
        files = sorted(p.rglob("*.parquet")) if p.exists() else []
        if not files:                       # Daft writes no file for an empty result: keep the schema readable
            import pyarrow as pa
            import pyarrow.parquet as pq
            p.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_batches([], schema=df.schema().to_pyarrow_schema()), str(p / "empty.parquet"))
            files = [p / "empty.parquet"]
        n = daft.read_parquet(uri).count_rows()
        ctx.counts[name] = n
        print(f"[ad-hardcase] wrote {name}: rows={n} files={len(files)} parquet ({time.perf_counter() - t0:.1f}s)",
              flush=True)
        return n
    df.write_lance(uri, mode="create")
    ds = lance.dataset(uri)
    n = ds.count_rows()
    target = 1 if name in _SMALL_TABLES else (ctx.write_partitions or 1)
    if ctx.is_ray and n and len(ds.get_fragments()) > target:
        ds.optimize.compact_files(target_rows_per_fragment=max(1, -(-n // target)))
        ds = lance.dataset(uri)
    ctx.counts[name] = n
    # 进度日志：大规模下 OOM/变慢时，run.log 能直接看出卡在哪张表（metrics 要跑完才落盘）
    print(f"[ad-hardcase] wrote {name}: rows={n} fragments={len(ds.get_fragments())} "
          f"({time.perf_counter() - t0:.1f}s)", flush=True)
    return n


def _back(ctx: _Ctx, name: str):
    import daft
    df = daft.read_parquet(_uri(ctx, name)) if _work_parquet(ctx, name) else daft.read_lance(_uri(ctx, name))
    return df.into_partitions(ctx.partitions) if ctx.partitions else df


class _Stage:
    """阶段计时 + 进程树 CPU 秒 + 阶段内峰值 RSS（墙钟不含 meter 自身的采样线程开销以外的任何东西）。"""

    def __init__(self, ctx: _Ctx, name: str):
        self.ctx, self.name = ctx, name

    def __enter__(self):
        print(f"[ad-hardcase] stage {self.name} start", flush=True)
        self.ctx.meter.reset_peak()
        self.cpu0 = self.ctx.meter.cpu_s()
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.t0
        cpu1 = self.ctx.meter.cpu_s()
        self.ctx.stage_s[self.name] = round(wall, 3)
        rows = self.ctx.stage_rows.get(self.name)
        self.ctx.stage_metrics[self.name] = {
            "wall_s": round(wall, 3),
            "cpu_s": None if self.cpu0 is None or cpu1 is None else round(cpu1 - self.cpu0, 3),
            "peak_rss_mb": self.ctx.meter.peak_mb(),
            "rows_processed": rows,
            "rows_per_s": round(rows / wall, 1) if rows is not None and wall > 0 else None,
        }


def _scope_samples(ctx: _Ctx):
    from daft import col
    return _read(ctx, "sample").where(col("scene_token").is_in(ctx.scene_tokens))


# ---------------------------------------------------------------------------
# A 读入、标准化
# ---------------------------------------------------------------------------
def _a_read(ctx: _Ctx) -> None:
    import daft
    from daft import col
    man = daft.read_json(str(ctx.manifest_jsonl)).select(
        col("path").alias("rel_path"), col("channel").alias("manifest_channel"),
        col("bytes").alias("manifest_bytes"))
    man = man.with_column("file_path", daft.lit(ctx.nusc_root.rstrip("/") + "/") + col("rel_path"))
    ctx.stage_rows["a_read"] = _write(ctx, man, "a_inputs")


# ---------------------------------------------------------------------------
# B 构建传感器索引（相对路径唯一键 Lance 索引；范围内 samples + sweeps）
# ---------------------------------------------------------------------------
_INDEX_KEEP = ("sample_data_token", "is_key_frame", "fileformat", "width", "height", "camera_intrinsic",
               "scene_token", *_EGO, *_CAL)


def _b_index(ctx: _Ctx) -> None:
    from daft import col
    samples = _scope_samples(ctx).select(col("token").alias("sample_token"), "scene_token")
    sd = _read(ctx, "sample_data").select(
        col("token").alias("sample_data_token"), "sample_token", "ego_pose_token", "calibrated_sensor_token",
        "filename", "fileformat", "is_key_frame", "timestamp", "width", "height", "json_row")
    if ctx.partitions:
        sd = sd.into_partitions(ctx.partitions)
    sd = sd.join(samples, on="sample_token")
    cs = _read(ctx, "calibrated_sensor").select(
        col("token").alias("calibrated_sensor_token"), "sensor_token", "camera_intrinsic",
        *_vec_cols("c_", "translation", ("tx", "ty", "tz")), *_vec_cols("c_", "rotation", ("qw", "qx", "qy", "qz")))
    sensor = _read(ctx, "sensor").select(col("token").alias("sensor_token"), "channel", "modality")
    ego = _read(ctx, "ego_pose").select(
        col("token").alias("ego_pose_token"),
        *_vec_cols("e_", "translation", ("tx", "ty", "tz")), *_vec_cols("e_", "rotation", ("qw", "qx", "qy", "qz")))
    idx = (sd.join(cs, on="calibrated_sensor_token").join(sensor, on="sensor_token").join(ego, on="ego_pose_token")
           .exclude("calibrated_sensor_token", "sensor_token", "ego_pose_token"))
    idx = idx.with_column("basename", col("filename").regexp_extract(r"([^/]+)$", 1))
    # filename 是唯一 join 键。官方 sample_data 有少量文件被两条记录引用（同 log 相邻 scene 交界、时间几乎重合的
    # 两个 sample 共用一帧 RADAR）。口径：**先限定本档范围，再按源 JSON 顺序保留首次出现**——范围外的那条不抢
    # 范围内 sample 的文件；范围内仍重复时与参照脚本 build_nusc_index_lance 的 keep-first 一致。丢弃数见 summary。
    keep = idx.groupby("filename").agg(col("json_row").min().alias("_keep_row"))
    idx = (idx.join(keep, on="filename").where(col("json_row") == col("_keep_row"))
           .exclude("_keep_row", "json_row"))
    ctx.stage_rows["b_index"] = _write(ctx, idx, "hc_sensor_index")


# ---------------------------------------------------------------------------
# C 数据关联（LAS ad_index_lookup_join）+ 时间对齐
# ---------------------------------------------------------------------------
def _c_associate(ctx: _Ctx) -> None:
    from daft import DataType, col

    from runner.pipeline_builder import _apply_join
    p = ctx.params
    step = {"dj_ops": "ad_index_lookup_join",
            "params": {"index_uri": _uri(ctx, "hc_sensor_index"), "keep_columns": list(_INDEX_KEEP)}}
    if "assoc" in ctx.native_ops:
        from runner.ad_hardcase_native_ops import associate_native
        df = associate_native(_back(ctx, "a_inputs"), "file_path", _uri(ctx, "hc_sensor_index"), list(_INDEX_KEEP),
                              write=lambda d, n: _write(ctx, d, n), back=lambda n: _back(ctx, n),
                              uri=lambda n: _uri(ctx, n))
    else:
        df, _ = _apply_join(_back(ctx, "a_inputs"), "file_path", step)
    df = df.with_columns({
        "index_status": col("ad_index_json").jq(".index_status").replace('"', ""),
        "file_exists": col("ad_index_json").jq(".file_exists") == "true",
    })
    df = df.exclude(*[c for c in ("_ad_relkey", "filename") if c in df.column_names])
    _write(ctx, df, "c_joined")
    j = _back(ctx, "c_joined")
    ref = (j.where((col("channel") == p.lidar_channel) & col("is_key_frame"))
           .groupby("sample_token").agg(col("timestamp").min().alias("lidar_ref_ts")))
    rec = j.join(ref, on="sample_token", how="left")
    dt = (col("timestamp") - col("lidar_ref_ts")).abs().cast(DataType.float64()) / 1000.0
    rec = rec.with_columns({"sensor_dt_ms": dt, "sync_ok": (dt <= p.max_sensor_dt_ms).fill_null(False)})
    from runner.ad_hardcase_native_ops import F_COLS
    if set(F_COLS) <= set(rec.column_names):
        # native assoc: keep downloaded size/header next to the records for stage D (no D-side join)
        _write(ctx, rec, "c_records_f")
        rec = _back(ctx, "c_records_f").exclude(*F_COLS)
    ctx.stage_rows["c_associate"] = _write(ctx, rec, "hc_sensor_records")


# ---------------------------------------------------------------------------
# D 质量过滤（传感器级 + 标注级）
# ---------------------------------------------------------------------------
def _d_quality(ctx: _Ctx, udfs: dict) -> None:
    import daft
    import daft.functions as F
    from daft import col
    p = ctx.params
    rec = _back(ctx, "hc_sensor_records")
    if "health" in ctx.native_ops:
        from runner.ad_hardcase_native_ops import file_health_native
        if not (_uri_path := Path(_uri(ctx, "c_records_f"))).exists():
            raise RuntimeError(f"native health needs native assoc ({_uri_path} missing)")
        rec = file_health_native(_back(ctx, "c_records_f"))
    else:
        rec = rec.with_column("_h", udfs["file_health"](col("file_path"), col("channel"), col("manifest_bytes")))
    rec = rec.with_columns({"file_bytes": col("_h")["file_bytes"], "healthy": col("_h")["healthy"],
                            "health_reason": col("_h")["health_reason"]}).exclude("_h")
    keep_fp = rec.groupby("sample_data_token").agg(col("file_path").min().alias("_keep_fp"))
    rec = rec.join(keep_fp, on="sample_data_token", how="left")
    missing_field = (col("sample_data_token").is_null() | col("sample_token").is_null()
                     | col("channel").is_null() | col("timestamp").is_null())
    code = (F.when(col("index_status") == "missing_file", "missing_file")
            .when(col("index_status") == "unmatched", "unmatched")
            .when(missing_field, "missing_field")
            .when(col("timestamp") <= 0, "bad_timestamp")
            .when(~col("healthy"), "file_unhealthy")
            .when(~col("sync_ok"), "sync_out_of_range")
            .when(col("file_path") != col("_keep_fp"), "duplicate_sample_data")
            .otherwise(None))
    rec = rec.with_column("failure_code", code).exclude("_keep_fp")
    n_fail = _write(ctx, rec.where(col("failure_code").not_null()), "hc_sensor_failures")
    n_ok = _write(ctx, rec.where(col("failure_code").is_null()).exclude("failure_code", "health_reason"),
                  "d_sensor_ok")

    # 标注级：sample 七路（6 CAM + LIDAR）合格记录各恰 1 条才算完整
    ok = _back(ctx, "d_sensor_ok").where(col("channel").is_in(list(p.geometry_channels)))
    complete = ok.groupby("sample_token").agg(col("channel").count_distinct().alias("_n_ch"),
                                              col("channel").count().alias("_n_rows"))
    complete = complete.with_column(
        "sample_complete", (col("_n_ch") == len(p.geometry_channels)) & (col("_n_rows") == len(p.geometry_channels)))
    scene = _read(ctx, "scene").select(col("token").alias("scene_token"), col("name").alias("scene_name"),
                                       col("description").alias("scene_description"), "log_token")
    log = _read(ctx, "log").select(col("token").alias("log_token"), "location")
    sample = (_scope_samples(ctx).select(col("token").alias("sample_token"), "scene_token",
                                         col("timestamp").alias("sample_ts"), col("prev").alias("prev_sample_token"))
              .join(scene, on="scene_token").join(log, on="log_token").exclude("log_token")
              .join(complete.select("sample_token", "sample_complete"), on="sample_token", how="left")
              .with_column("sample_complete", col("sample_complete").fill_null(False)))
    ann = _read(ctx, "sample_annotation").select(
        col("token").alias("ann_token"), "sample_token", "instance_token", "visibility_token",
        "attribute_tokens", "num_lidar_pts", "num_radar_pts",
        *_vec_cols("", "translation", ("tx", "ty", "tz")), *_vec_cols("", "size", ("w", "l", "h")),
        *_vec_cols("", "rotation", ("qw", "qx", "qy", "qz")))
    if ctx.partitions:
        ann = ann.into_partitions(ctx.partitions)
    ann = ann.join(sample, on="sample_token").distinct("ann_token")   # 重复数在 summarize 里离线统计
    category = (_read(ctx, "instance").select(col("token").alias("instance_token"), "category_token")
                .join(_read(ctx, "category").select(col("token").alias("category_token"),
                                                    col("name").alias("category_name")), on="category_token")
                .exclude("category_token"))
    rider = (ann.select("ann_token", "attribute_tokens").explode("attribute_tokens")
             .join(_read(ctx, "attribute").where(col("name") == p.rider_attribute)
                   .select(col("token").alias("attribute_tokens")), on="attribute_tokens")
             .select("ann_token").distinct().with_column("has_rider", daft.lit(True)))
    ann = (ann.exclude("attribute_tokens").join(category, on="instance_token", how="left")
           .join(rider, on="ann_token", how="left").with_column("has_rider", col("has_rider").fill_null(False)))
    ann = ann.with_column("vru_class", F.when(
        col("category_name").startswith(p.pedestrian_prefix), "pedestrian").when(
        col("category_name").is_in(list(p.cyclist_categories)) & col("has_rider"), "cyclist").otherwise(None))
    ann = ann.with_column("quality_status", F.when(~col("sample_complete"), "incomplete_sample")
                          .when((col("num_lidar_pts") + col("num_radar_pts")) == 0, "no_sensor_support")
                          .otherwise("ok"))
    n_ann = _write(ctx, ann, "d_annotations")
    ctx.stage_rows["d_quality"] = n_fail + n_ok + n_ann


# ---------------------------------------------------------------------------
# E 几何关联
# ---------------------------------------------------------------------------
def _vru_label_indices(ctx: _Ctx) -> frozenset[int]:
    """lidarseg 类别 index 中属于 VRU（行人 + 两轮车）的集合；无 lidarseg 时为空。"""
    import lance
    p = ctx.params
    if not (ctx.tables_dir / "lidarseg.lance").exists():
        return frozenset()
    cat = lance.dataset(str(ctx.tables_dir / "category.lance")).to_table(columns=["name", "index"]).to_pylist()
    return frozenset(int(c["index"]) for c in cat if c["index"] is not None and (
        c["name"].startswith(p.pedestrian_prefix) or c["name"] in p.cyclist_categories))


def _e_geometry(ctx: _Ctx, udfs: dict) -> None:
    import daft
    import daft.functions as F
    from daft import DataType, col
    p = ctx.params
    root = daft.lit(ctx.nusc_root.rstrip("/") + "/")
    ok = _back(ctx, "d_sensor_ok")

    # ---- 每 sample 上下文：LIDAR 关键帧位姿 → 偏航/偏航角速度/转弯方向；自车位置 ∈ 路口 ----
    lidar = (ok.where(col("channel") == p.lidar_channel)
             .select("sample_token", col("sample_data_token").alias("lidar_sd_token"),
                     col("rel_path").alias("lidar_filename"), col("file_path").alias("lidar_path"),
                     col("timestamp").alias("lidar_ts"), *_EGO, *_CAL))
    lidar = lidar.with_column("ego_yaw", _yaw(col("e_qw"), col("e_qx"), col("e_qy"), col("e_qz")))
    prev = lidar.select(col("sample_token").alias("prev_sample_token"), col("ego_yaw").alias("prev_ego_yaw"),
                        col("lidar_ts").alias("prev_lidar_ts"))
    sample = (_scope_samples(ctx).select(col("token").alias("sample_token"), "scene_token",
                                         col("prev").alias("prev_sample_token"))
              .join(_read(ctx, "scene").select(col("token").alias("scene_token"), "log_token"), on="scene_token")
              .join(_read(ctx, "log").select(col("token").alias("log_token"), "location"), on="log_token")
              .exclude("log_token"))
    sc = sample.join(lidar, on="sample_token", how="left").join(prev, on="prev_sample_token", how="left")
    dt = (col("lidar_ts") - col("prev_lidar_ts")).cast(DataType.float64()) / 1e6
    sc = sc.with_column("ego_yaw_rate",
                        F.when(dt > 0, _wrap(col("ego_yaw") - col("prev_ego_yaw")) / dt).otherwise(None))
    thr = p.turn_yaw_rate_rad_s
    sc = sc.with_columns({
        "is_turning": (col("ego_yaw_rate").abs() > thr).fill_null(False),
        "turn_direction": F.when(col("ego_yaw_rate").is_null(), "unknown")
                           .when(col("ego_yaw_rate") > thr, "left").when(col("ego_yaw_rate") < -thr, "right")
                           .otherwise("straight"),
    }).exclude("prev_ego_yaw", "prev_lidar_ts")
    # 先只带包围盒四个数做 sample×路口 join + 原生预筛（全量 trainval ≈3.4 万 sample × 每城数百路口），
    # 命中的少量候选对再按 segment_token 取多边形顶点进 UDF——不让顶点列表跟着千万级中间行复制
    inter = _read(ctx, MAP_TABLE)
    bbox = inter.select("location", "segment_token", "min_x", "max_x", "min_y", "max_y")
    pairs = (sc.where(col("e_tx").not_null()).select("sample_token", "location", "e_tx", "e_ty")
             .join(bbox, on="location")
             .where((col("e_tx") >= col("min_x")) & (col("e_tx") <= col("max_x"))
                    & (col("e_ty") >= col("min_y")) & (col("e_ty") <= col("max_y")))
             .select("sample_token", "segment_token", "e_tx", "e_ty")
             .join(inter.select("segment_token", "xs", "ys", "hole_xs", "hole_ys"), on="segment_token"))
    if "polygon" in ctx.native_ops:
        from runner.ad_hardcase_native_ops import polygon_inside_native
        pairs = polygon_inside_native(pairs, write=lambda d, n: _write(ctx, d, n), back=lambda n: _back(ctx, n))
    else:
        pairs = pairs.with_column("inside", udfs["ego_in_polygon"](
            col("e_tx"), col("e_ty"), col("xs"), col("ys"), col("hole_xs"), col("hole_ys")))
    _write(ctx, pairs.where(col("inside")).select("sample_token", "segment_token"), "e_intersection_hits")
    hits = _back(ctx, "e_intersection_hits").groupby("sample_token").agg(
        col("segment_token").count().alias("n_intersection_hits"))
    sc = sc.join(hits, on="sample_token", how="left").with_column(
        "n_intersection_hits", col("n_intersection_hits").fill_null(0))
    sc = sc.with_column("ego_in_intersection", col("n_intersection_hits") > 0)
    if (ctx.tables_dir / "lidarseg.lance").exists():
        seg = _read(ctx, "lidarseg").select(col("sample_data_token").alias("lidar_sd_token"),
                                            (root + col("filename")).alias("lidarseg_path"))
        sc = sc.join(seg, on="lidar_sd_token", how="left")
    else:
        sc = sc.with_column("lidarseg_path", daft.lit(None).cast(DataType.string()))
    _write(ctx, sc, "hc_sample_context")
    sc = _back(ctx, "hc_sample_context")

    # ---- 标注 × 自车：距离/方位（全部标注，不做阈值，供 F/G 用）----
    ann = _back(ctx, "d_annotations").join(
        sc.select("sample_token", "lidar_sd_token", "lidar_filename", col("e_tx").alias("_ex"),
                  col("e_ty").alias("_ey"), "ego_yaw", "ego_yaw_rate", "is_turning", "turn_direction",
                  "ego_in_intersection"), on="sample_token", how="left")
    dx, dy = col("tx") - col("_ex"), col("ty") - col("_ey")
    ann = ann.with_columns({"dist_m": (dx * dx + dy * dy).sqrt(),
                            "bearing_deg": _wrap(dy.arctan2(dx) - col("ego_yaw")).degrees()}).exclude("_ex", "_ey")
    okann = ann.where(col("quality_status") == "ok")

    # ---- 3D 框 → 6 路相机投影（全部合格标注）----
    cams = (ok.where(col("channel").is_in(list(p.cameras)))
            .select("sample_token", col("sample_data_token").alias("cam_sd_token"), "channel",
                    col("rel_path").alias("cam_filename"), col("file_exists").alias("cam_file_exists"),
                    "width", "height", "camera_intrinsic", *_EGO, *_CAL))
    pairs = okann.select("ann_token", "sample_token", *_BOX).join(cams, on="sample_token")
    if ctx.partitions:
        pairs = pairs.into_partitions(ctx.partitions)
    if ctx.camera_backend == "native":
        from runner.ad_hardcase_native_geometry import project_camera_native
        proj = project_camera_native(pairs)
    else:
        proj = pairs.with_column("proj", udfs["box_camera_projection"](
            *[col(c) for c in _POSE_ARGS], col("camera_intrinsic"), col("width"), col("height")))
    n_proj = _write(ctx, proj.select("ann_token", "sample_token", "cam_sd_token", "channel", "cam_filename",
                                     "cam_file_exists", col("proj").unnest()), "hc_camera_projections")
    vis = (_back(ctx, "hc_camera_projections").where(col("visible") & col("cam_file_exists"))
           .groupby("ann_token").agg(col("channel").count().alias("n_visible_cams"),
                                     col("channel").list_agg().list_sort().alias("visible_cams")))
    _write(ctx, vis, "e_vis")

    # ---- LIDAR：按 sample 打包合格标注框，点云每 sample 只读一次 ----
    boxes = (okann.select("sample_token", F.to_struct(col("ann_token"), *[col(c) for c in _BOX]).alias("box"))
             .groupby("sample_token").agg(col("box").list_agg().alias("boxes")))
    grp = boxes.join(sc.select("sample_token", "lidar_path", "lidarseg_path", *_EGO, *_CAL), on="sample_token")
    if ctx.partitions:
        grp = grp.into_partitions(ctx.partitions)
    if "lidar" in ctx.native_ops:
        from runner.ad_hardcase_native_ops import lidar_support_native
        _write(ctx, lidar_support_native(okann, sc, _vru_label_indices(ctx),
                                         write=lambda d, n: _write(ctx, d, n), back=lambda n: _back(ctx, n),
                                         uri=lambda n: _uri(ctx, n)),
               "hc_lidar_support")
    else:
        ls = grp.with_column("ls", udfs["lidar_box_stats"](
            col("lidar_path"), col("lidarseg_path"), *[col(c) for c in _EGO], *[col(c) for c in _CAL], col("boxes")))
        _write(ctx, ls.select("sample_token", "ls").explode("ls").select("sample_token", col("ls").unnest()),
               "hc_lidar_support")

    # ---- 汇总成 hc_object_frames + 标注级失败表 ----
    lsup = _back(ctx, "hc_lidar_support").exclude("sample_token")
    of = (ann.join(_back(ctx, "e_vis"), on="ann_token", how="left")
          .with_columns({"n_visible_cams": col("n_visible_cams").fill_null(0)})
          .join(lsup, on="ann_token", how="left"))
    n_of = _write(ctx, of, "hc_object_frames")
    fail_cols = ("ann_token", "sample_token", "scene_token", "instance_token", "failure_code",
                 "lidar_filename", "failure_detail")
    of = _back(ctx, "hc_object_frames")
    quality = (of.where(col("quality_status") != "ok")
               .with_columns({"failure_code": col("quality_status"),
                              "failure_detail": daft.lit(None).cast(DataType.string())}).select(*fail_cols))
    lidar_fail = (of.where(col("lidar_read_error").not_null())
                  .with_columns({"failure_code": daft.lit(LIDAR_READ_FAILURE),
                                 "failure_detail": col("lidar_read_error")}).select(*fail_cols))
    _write(ctx, quality.concat(lidar_fail), "hc_failures")
    ctx.stage_rows["e_geometry"] = n_of + n_proj


# ---------------------------------------------------------------------------
# F 候选对象与事件规则
# ---------------------------------------------------------------------------
def _f_rules(ctx: _Ctx) -> None:
    import daft
    from daft import col
    p = ctx.params
    if p.scene_rule not in SCENE_RULES:
        raise ValueError(f"scene_rule={p.scene_rule!r} 不在 {SCENE_RULES}")
    context = {"turn_or_intersection": col("is_turning") | col("ego_in_intersection"),
               "turn": col("is_turning"), "intersection": col("ego_in_intersection"),
               "none": daft.lit(True)}[p.scene_rule]
    of = _back(ctx, "hc_object_frames")
    base = of.where((col("quality_status") == "ok") & col("vru_class").not_null()
                    & col("lidar_read_error").is_null())
    cand = base.with_columns({"rule_near": col("dist_m") < p.near_m, "rule_visible": col("n_visible_cams") > 0,
                              "rule_context": context})
    cand = cand.where(col("rule_near") & col("rule_visible") & col("rule_context"))
    ctx.stage_rows["f_rules"] = _write(ctx, cand, "hc_candidates")


# ---------------------------------------------------------------------------
# G 连续帧接近趋势
# ---------------------------------------------------------------------------
def _g_trend(ctx: _Ctx) -> None:
    import daft.functions as F
    from daft import DataType, col
    p = ctx.params
    cand = _back(ctx, "hc_candidates")
    # 前一帧距离取 E 阶段未经 F 阈值的全部记录（刚进入近距离的对象也能比）
    prev = (_back(ctx, "hc_object_frames").where(col("dist_m").not_null())
            .select("instance_token", col("sample_token").alias("prev_sample_token"),
                    col("dist_m").alias("prev_dist_m"), col("sample_ts").alias("prev_sample_ts")))
    cand = cand.join(prev, on=["instance_token", "prev_sample_token"], how="left")
    delta = col("prev_dist_m") - col("dist_m")
    dt = (col("sample_ts") - col("prev_sample_ts")).cast(DataType.float64()) / 1e6
    cand = cand.with_columns({
        "approach_delta_m": delta,
        "approach_rate_mps": F.when(dt > 0, delta / dt).otherwise(None),
        "trend_status": F.when(col("prev_sample_token") == "", "no_prev_sample")
                         .when(col("prev_dist_m").is_null(), "no_prev_match")
                         .when(delta > p.approach_min_delta_m, "approaching")
                         .otherwise("not_approaching"),
    })
    n = _write(ctx, cand, "hc_trends")
    _write(ctx, _back(ctx, "hc_trends").where(col("trend_status") == "approaching"), "hc_events")
    ctx.stage_rows["g_trend"] = n


# ---------------------------------------------------------------------------
# H 向量化与落盘（描述 / Embedding 分别计时）
# ---------------------------------------------------------------------------
def _h_describe(ctx: _Ctx, udfs: dict) -> None:
    from daft import col
    ev = _back(ctx, "hc_events")
    desc_l = col("scene_description").lower()
    ev = ev.with_columns({
        "description": udfs["event_description"](*[col(c) for c in udfs["desc_cols"]]),
        "tag_night": desc_l.contains("night"), "tag_rain": desc_l.contains("rain"),
        "tag_intersection": col("ego_in_intersection"), "tag_turning": col("is_turning"),
    })
    ctx.stage_rows["h_describe"] = _write(ctx, ev.select(
        "ann_token", "sample_token", "scene_token", "scene_name", "instance_token", "vru_class", "dist_m",
        "turn_direction", "description", "tag_night", "tag_rain", "tag_intersection", "tag_turning"),
        "hc_event_descriptions")


def _vector_fn(ctx: _Ctx):
    from ops.vectorize_ops import resolve_vector_fn
    return resolve_vector_fn("vectorize_mapper", {"dim": ctx.params.embed_dim, "model_name": ctx.params.embed_model})


def _model_load_union_s(path: str | None, t_start: float, t_end: float) -> tuple[float | None, int]:
    """模型加载探针（ops._model_load_probe，VOLC_MODEL_LOAD_DIAG）记录里落在 [t_start, t_end] 的加载区间并集秒数。

    UDF 跑在独立进程里，主进程的预热帮不到它，加载必然落进 H 阶段窗口；单独报出来，
    让"Embedding 推理"与"模型加载"分开计时（多进程并发加载按区间并集算，不按求和）。
    """
    if not path:
        return None, 0                      # 探针未开：未知，不记 0
    if not Path(path).is_file():
        return 0.0, 0                       # 探针开着但窗口内没有任何真实加载（模型已在窗口外预热）
    iv = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        end, start = float(r["ts"]), float(r["ts"]) - float(r["t_load_s"])
        if end >= t_start and start <= t_end:
            iv.append((max(start, t_start), min(end, t_end)))
    tot, cur = 0.0, None
    for a, b in sorted(iv):
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        tot += cur[1] - cur[0]
    return round(tot, 3), len(iv)


def _h_embed(ctx: _Ctx) -> None:
    from daft import DataType, col

    from runner.pipeline_builder import _make_vector_mapper_udf
    d = _back(ctx, "hc_event_descriptions")
    if ctx.is_ray:
        # 描述表按小表收成了 1 片；embedding 是逐行模型推理，要显式铺开才有并行（--partitions 优先）
        n = ctx.partitions or min(32, os.cpu_count() or 1)
        d = d.into_partitions(n)
        ctx.extra["h_embed_partitions"] = n
    # torch 不在 Daft 的 Rust UDF 线程上直接跑（否则 pybind11 线程状态段错误，见 _make_vector_mapper_udf）
    mode = os.environ.get("VOLC_HC_EMBED_EXEC", "python_thread")
    d = d.with_column("embedding", _make_vector_mapper_udf(_vector_fn(ctx), exec_mode=mode)(col("description"))
                      .cast(DataType.fixed_size_list(DataType.float32(), ctx.params.embed_dim)))
    t0 = time.time()
    ctx.stage_rows["h_embed"] = _write(ctx, d, "hc_event_embeddings")
    ctx.extra["h_embed_model_load"] = _model_load_union_s(os.environ.get("VOLC_MODEL_LOAD_DIAG_FILE"), t0, time.time())


# ---------------------------------------------------------------------------
# I 查询与回归集生成
# ---------------------------------------------------------------------------
def _query_filter(filters: tuple[tuple[str, Any], ...]):
    import daft
    from daft import col
    expr = daft.lit(True)
    for k, v in filters:
        expr = expr & (col(k) == v)
    return expr


def _deterministic_topk(uri: str, query, k: int, n_rows: int, nprobes: int | None) -> list[dict[str, Any]]:
    """Top-K 且结果确定：描述是模板生成的，不维护者件可能文本相同 → 向量相同 → 距离并列。并列项按 ann_token 排；
    逐步多取候选直到第 K 名的并列组完整取到（或取完全表）。nprobes=索引分区数 → 小表上即精确检索。"""
    from runner.vector_index import topk_search
    want = min(k, n_rows)
    fetch = min(n_rows, max(want * 4, want + 8))
    while True:
        hits = topk_search(uri, "embedding", query, fetch, nprobes=nprobes,
                           extra_columns=["ann_token", "sample_token", "scene_token", "description"])
        hits.sort(key=lambda h: (float(h["_distance"]), h["ann_token"]))
        if fetch >= n_rows or len(hits) <= want or float(hits[-1]["_distance"]) > float(hits[want - 1]["_distance"]):
            return hits[:want]
        fetch = min(n_rows, fetch * 2)


def _i_query(ctx: _Ctx, *, model_chain: bool, checkpoint_uri: str | None) -> None:
    import daft
    import daft.functions as F
    from daft import DataType, col

    from runner.pipeline_builder import _apply_join
    p = ctx.params
    phase = ctx.extra.setdefault("i_phase_s", {})
    t_phase = time.perf_counter()
    # ---- 场景分组统计 ----
    ev = _back(ctx, "hc_events")
    stats = ev.groupby("scene_token").agg(
        col("ann_token").count().alias("n_events"),
        col("instance_token").count_distinct().alias("n_event_instances"),
        (col("vru_class") == "pedestrian").cast(DataType.int64()).sum().alias("n_pedestrian_events"),
        (col("vru_class") == "cyclist").cast(DataType.int64()).sum().alias("n_cyclist_events"),
        col("is_turning").cast(DataType.int64()).sum().alias("n_turning_events"),
        col("ego_in_intersection").cast(DataType.int64()).sum().alias("n_intersection_events"),
        col("dist_m").min().alias("min_event_dist_m"),
        col("sample_ts").min().alias("clip_start_ts"), col("sample_ts").max().alias("clip_end_ts"),
        col("sample_token").list_agg_distinct().list_sort().alias("event_sample_tokens"))
    cand = _back(ctx, "hc_candidates").groupby("scene_token").agg(col("ann_token").count().alias("n_candidates"))
    scope = (_read(ctx, "scene").where(col("token").is_in(ctx.scene_tokens))
             .select(col("token").alias("scene_token"), col("name").alias("scene_name"), "log_token")
             .join(_read(ctx, "log").select(col("token").alias("log_token"), "location"), on="log_token")
             .exclude("log_token"))
    out = (scope.join(cand, on="scene_token", how="left").join(stats, on="scene_token", how="left")
           .with_columns({c: col(c).fill_null(0) for c in (
               "n_candidates", "n_events", "n_event_instances", "n_pedestrian_events", "n_cyclist_events",
               "n_turning_events", "n_intersection_events")}))
    n_rows = _write(ctx, out.sort("scene_name"), "hc_scene_stats")
    phase["scene_stats_s"] = round(time.perf_counter() - t_phase, 6)
    t_phase = time.perf_counter()

    # ---- 回归集 clip manifest：每事件带该 sample 全部 12 路传感器 token/文件，按 scene 划 split ----
    sens = (_back(ctx, "hc_sensor_records").where(col("index_status") == "indexed")
            .select("sample_token", (col("channel") + "|" + col("sample_data_token") + "|" + col("rel_path"))
                    .alias("_s"))
            .groupby("sample_token").agg(col("_s").list_agg().list_sort().alias("sensor_records")))
    clips = (_back(ctx, "hc_events").select("ann_token", "instance_token", "scene_token", "scene_name",
                                            "sample_token", "sample_ts", "vru_class", "dist_m", "approach_delta_m",
                                            "lidar_sd_token", "visible_cams")
             .join(sens, on="sample_token", how="left"))
    clips = clips.with_column("split", F.when((col("scene_token").hash() % 5) == 0, "val").otherwise("train"))
    ckpt = checkpoint_uri or _uri(ctx, "clip_checkpoint")
    ctx.extra["clip_checkpoint_preexisting"] = Path(ckpt).exists()
    clips, _ = _apply_join(clips, "ann_token", {"dj_ops": "anti_join",
                                                "params": {"checkpoint_uri": ckpt, "key": "ann_token"}})
    n_clips = _write(ctx, clips, "hc_regression_clips")
    import lance
    new_keys = lance.dataset(_uri(ctx, "hc_regression_clips")).to_table(columns=["ann_token"])
    if new_keys.num_rows:
        lance.write_dataset(new_keys, ckpt, mode="append" if Path(ckpt).exists() else "create")
    n_rows += n_clips
    phase["regression_clips_and_checkpoint_s"] = round(time.perf_counter() - t_phase, 6)

    # ---- 向量检索 + 标签/阈值过滤（完整模型链）----
    if model_chain:
        from runner.vector_index import build_vector_index
        emb_uri = _uri(ctx, "hc_event_embeddings")
        n_emb = ctx.counts.get("hc_event_embeddings", 0)
        t_phase = time.perf_counter()
        ctx.extra["vector_index"] = build_vector_index(emb_uri, "embedding") if n_emb else None
        phase["index_build_s"] = round(time.perf_counter() - t_phase, 6)
        t_phase = time.perf_counter()
        vec = _vector_fn(ctx)
        rows: list[dict[str, Any]] = []
        desc = _back(ctx, "hc_event_descriptions")
        for name, text, filters in p.queries:
            tag_hits = set(desc.where(_query_filter(filters)).select("ann_token").to_pydict()["ann_token"])
            ctx.extra.setdefault("tag_filter_matches", {})[name] = len(tag_hits)
            if not n_emb:
                continue
            vi = ctx.extra.get("vector_index") or {}
            hits = _deterministic_topk(emb_uri, vec(text), p.topk, n_emb, vi.get("num_partitions"))
            for rank, h in enumerate(hits, 1):
                rows.append({"query_name": name, "query_text": text, "rank": rank, "ann_token": h["ann_token"],
                             "sample_token": h["sample_token"], "scene_token": h["scene_token"],
                             "description": h["description"], "distance": float(h["_distance"]),
                             "tag_match": h["ann_token"] in tag_hits})
        import pyarrow as pa
        tbl = pa.Table.from_pylist(rows, schema=pa.schema([
            ("query_name", pa.string()), ("query_text", pa.string()), ("rank", pa.int64()),
            ("ann_token", pa.string()), ("sample_token", pa.string()), ("scene_token", pa.string()),
            ("description", pa.string()), ("distance", pa.float64()), ("tag_match", pa.bool_())]))
        n_rows += _write(ctx, daft.from_arrow(tbl), "hc_query_results")
        # 人工相关性标注表（Precision@K/Recall@K 需人工判定，见 scripts/validation/ad_hardcase_precision_at_k.py）
        sheet = ctx.out_dir / "query_labeling_sheet.jsonl"
        sheet.write_text("".join(json.dumps({**r, "relevant": None}, ensure_ascii=False) + "\n" for r in rows),
                         encoding="utf-8")
        ctx.extra["labeling_sheet"] = str(sheet)
        phase["retrieval_s"] = round(time.perf_counter() - t_phase, 6)
    ctx.stage_rows["i_query"] = n_rows


def _perf_ctl(cmd: str) -> None:
    """perf record --control fifo 开关：只采五阶段计算窗口（排除 import/建表/汇总）。

    由 scripts/profiling/ad_hardcase_rust_share.sh 设 VOLC_PERF_CTL_FIFO / VOLC_PERF_ACK_FIFO；未设 = no-op。
    写命令后等 ack，保证 enable 真正生效后才开跑。
    """
    ctl = os.environ.get("VOLC_PERF_CTL_FIFO")
    if not ctl:
        return
    with open(ctl, "w") as f:
        f.write(cmd + "\n")
    ack = os.environ.get("VOLC_PERF_ACK_FIFO")
    if ack:
        with open(ack) as f:
            f.readline()


def _resolve_camera_backend(camera_backend: str | None) -> str:
    backend = camera_backend if camera_backend is not None else os.environ.get("VOLC_HC_CAMERA_BACKEND", "native")
    if backend not in ("numpy", "native"):
        raise ValueError(f"Invalid camera_backend {backend!r}; expected 'numpy' or 'native'")
    return backend


# ---------------------------------------------------------------------------
# J 相机帧解码 + 复核缩略图（全部用 Daft 原生图像算子：download → decode → resize → encode）
#   范围：本档 hc_sensor_index 里的相机记录；keyframes = 关键帧，all = 关键帧 + 12 Hz sweeps
# ---------------------------------------------------------------------------
IMAGE_SCOPES = ("none", "keyframes", "all")
THUMB_W, THUMB_H = 400, 225                    # 复核缩略图，保持 nuScenes 相机 16:9
IMAGE_BATCH_ROWS = int(os.environ.get("VOLC_HC_IMAGE_BATCH_ROWS", 16))
IMAGE_ROWS_PER_PARTITION = 1100


def _j_camera(ctx: _Ctx) -> None:
    import daft.functions as F
    from daft import col, lit
    idx = _back(ctx, "hc_sensor_index").where(col("modality") == "camera")
    if ctx.image_scope == "keyframes":
        idx = idx.where(col("is_key_frame"))
    idx = idx.select("sample_data_token", "sample_token", "channel", "is_key_frame", "timestamp", "width", "height",
                     (lit(ctx.nusc_root.rstrip("/") + "/") + col("filename")).alias("file_path"))
    if ctx.is_ray and ctx.write_partitions:
        # 铺满两个 worker 节点；每个分区不超过约 IMAGE_ROWS_PER_PARTITION 帧，否则全部帧（含 sweeps，约 120 万）
        # 时单个分区的缩略图在写出前一起驻留内存，整机内存不够（关键帧时仍是集群 CPU 数个分区）
        n = idx.count_rows()
        idx = idx.into_partitions(max(ctx.write_partitions, -(-n // IMAGE_ROWS_PER_PARTITION)))
    # 每批只放少量帧：解码后的整幅图（1600x900 RGB 约 4.3 MB）按批同时驻留内存，默认批大小会占满整机内存
    idx = idx.into_batches(IMAGE_BATCH_ROWS)
    raw = F.download(col("file_path"), on_error="null")
    thumb = F.encode_image(F.resize(F.decode_image(raw, on_error="null"), THUMB_W, THUMB_H), "JPEG")
    out = idx.with_column("thumb", thumb)
    out = out.with_columns({"image_ok": col("thumb").not_null(),
                            "thumb_bytes": F.length(col("thumb"))}).exclude("file_path")
    ctx.stage_rows["j_camera"] = _write(ctx, out, "hc_camera_frames")


def run_ad_hardcase(tables_dir: str, out_dir: str, *, nusc_root: str, tier: str,
                    scope_config: str | Path = DEFAULT_SCOPE_CONFIG, verify_sensors: str = "sha",
                    verify_workers: int = 16, partitions: int | None = None,
                    params: HardcaseParams | None = None, model_chain: bool = True,
                    checkpoint_uri: str | None = None, camera_backend: str | None = None,
                    run_stage_i: bool = True) -> dict[str, Any]:
    """跑 A–I → 输出 Lance 表 + 分阶段耗时/CPU 秒/峰值 RSS/行吞吐 + golden run_result。

    范围 = 已提交分档 (dataset version, tier)；计时窗口前按冻结 sensor manifest 复核传感器文件。
    model_chain=False → "无模型的几何+索引基线"（跳过 H 与 I 的向量检索）。
    run_stage_i=True（默认）= v1 原样 inline 跑 I；False = 显式候选 pipeline_ad_hardcase_core（A–H + J，不跑 I、
    不产出 I 表），I 由 runner.ad_hardcase_query 读本次产出另行完成。
    """
    if not run_stage_i and checkpoint_uri is not None:
        raise ValueError("run_stage_i=False 不跑 I，不接受 checkpoint_uri（回归集 checkpoint 属于独立 I 候选）")
    camera_backend = _resolve_camera_backend(camera_backend)
    from runner.ad_hardcase_native_ops import resolve_native_ops
    native_ops = resolve_native_ops(os.environ.get("VOLC_HC_NATIVE_OPS"))
    work_format = os.environ.get("VOLC_HC_WORK_FORMAT", "parquet")
    # 默认解码全部相机帧：关键帧由 sensor manifest 冻结，sweeps 由 camera_sweeps manifest 冻结（缺清单直接失败）。
    # keyframes 只作诊断（正式 golden 拒收）；none 用于联合产线 S1，只复核关键帧清单
    image_scope = os.environ.get("VOLC_HC_IMAGE_SCOPE", "all")
    if image_scope not in IMAGE_SCOPES:
        raise ValueError(f"VOLC_HC_IMAGE_SCOPE={image_scope!r}; expected one of {IMAGE_SCOPES}")
    if work_format not in ("lance", "parquet"):
        raise ValueError(f"VOLC_HC_WORK_FORMAT={work_format!r}; expected lance or parquet")
    tdir = Path(tables_dir)
    mpath = tdir / "_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"{mpath} 不存在；先跑 scripts/data/build_nusc_tables_lance.py")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if not (tdir / f"{MAP_TABLE}.lance").exists():
        raise FileNotFoundError(f"缺 {tdir}/{MAP_TABLE}.lance；F 阶段路口规则需要 nuScenes-map-expansion v1.3"
                                f"（解压到 <nusc_root>/maps/expansion 后重跑 build_nusc_tables_lance.py）")
    if not nusc_root or not Path(nusc_root).is_dir():
        raise FileNotFoundError(f"nuScenes 根不存在: {nusc_root!r}（传感器文件按 <root>/<filename> 解析）")
    p = params or HardcaseParams()
    tier_spec = load_tier(scope_config, manifest.get("version"), tier)
    scene_tokens = resolve_scene_tokens(tdir, tier_spec["names"])
    sensors = verify_sensor_manifest(tdir, str(nusc_root), tier_spec, scene_tokens, p,
                                     manifest.get("fingerprint"), mode=verify_sensors, workers=verify_workers)
    camera_sweeps = (verify_camera_sweep_manifest(tdir, str(nusc_root), tier_spec, scene_tokens, manifest.get("fingerprint"),
                                                  mode=verify_sensors, workers=verify_workers)
                     if image_scope == "all" else None)
    meter = _Meter()
    import daft
    ctx = _Ctx(is_ray=daft.get_or_create_runner().name == "ray",
               tables_dir=tdir, out_dir=Path(out_dir), nusc_root=str(nusc_root),
               manifest_jsonl=sensor_manifest_paths(tdir, tier)[0],
               camera_sweep_jsonl=camera_sweep_manifest_paths(tdir, tier)[0] if camera_sweeps else None,
               partitions=partitions, params=p,
               meter=meter, scene_tokens=scene_tokens, camera_backend=camera_backend,
               native_ops=native_ops, work_format=work_format, image_scope=image_scope)
    if ctx.is_ray:
        import ray
        ctx.write_partitions = partitions or max(1, int(ray.cluster_resources().get("CPU", 1)))
    udfs = _make_udfs(_vru_label_indices(ctx))
    # 一次性导入预热（不计时/不采样）：Daft 的 PySeries.from_pylist 首次遇到 numpy 整数标量会 import
    # torch(+CUDA 库)，本地主机实测占采样窗口 ~9%。预热同一路径把它挪到窗口外；完整模型链顺带预载模型。
    tw = time.perf_counter()
    import daft
    daft.Series.from_pylist([np.int64(0)])
    import runner.pipeline_builder  # noqa: F401 — LAS 算子实现所在模块，import 成本不进窗口
    if model_chain:
        _vector_fn(ctx)("warmup")
    warmup_s = round(time.perf_counter() - tw, 3)

    # 模型加载探针：H 阶段 UDF 在独立进程里重新加载模型，记下加载区间以便与推理分开报（CLI 已在 Ray 启动前设好，
    # 这里只在直接调用 runner 时兜底；文件放本次输出目录，跑前清空）
    os.environ.setdefault("VOLC_MODEL_LOAD_DIAG", "1")
    os.environ.setdefault("VOLC_MODEL_LOAD_DIAG_FILE", str(ctx.out_dir / "_work" / "model_load_diag.jsonl"))
    Path(os.environ["VOLC_MODEL_LOAD_DIAG_FILE"]).parent.mkdir(parents=True, exist_ok=True)
    Path(os.environ["VOLC_MODEL_LOAD_DIAG_FILE"]).unlink(missing_ok=True)
    meter.start()
    _perf_ctl("enable")
    t0 = time.perf_counter()
    stages = [("a_read", lambda: _a_read(ctx)), ("b_index", lambda: _b_index(ctx)),
              ("c_associate", lambda: _c_associate(ctx)), ("d_quality", lambda: _d_quality(ctx, udfs)),
              ("e_geometry", lambda: _e_geometry(ctx, udfs)), ("f_rules", lambda: _f_rules(ctx)),
              ("g_trend", lambda: _g_trend(ctx))]
    if model_chain:
        stages += [("h_describe", lambda: _h_describe(ctx, udfs)), ("h_embed", lambda: _h_embed(ctx))]
    if run_stage_i:
        stages += [("i_query", lambda: _i_query(ctx, model_chain=model_chain, checkpoint_uri=checkpoint_uri))]
    if image_scope != "none":
        stages += [("j_camera", lambda: _j_camera(ctx))]
    for name, fn in stages:
        with _Stage(ctx, name):
            fn()
    total_s = round(time.perf_counter() - t0, 3)
    _perf_ctl("disable")
    peak_total = meter.peak_mb()
    meter.stop()

    summary = summarize_outputs(ctx, model_chain=model_chain, stage_i=run_stage_i)
    h = ctx.stage_metrics.get("h_embed")
    if h is not None:
        load_s, n_loads = ctx.extra.get("h_embed_model_load") or (None, 0)
        h["model_load_s"], h["n_model_loads"] = load_s, n_loads
        h["partitions"] = ctx.extra.get("h_embed_partitions")
        h["embed_wall_s_excl_model_load"] = None if load_s is None else round(h["wall_s"] - load_s, 3)
    e = ctx.stage_metrics.get("e_geometry") or {}
    e["lidar_points"] = summary["lidar_points_read"]
    e["lidar_points_per_s"] = (round(summary["lidar_points_read"] / e["wall_s"], 1)
                               if e.get("wall_s") else None)
    tables = OUTPUT_TABLES if model_chain else BASELINE_TABLES
    if not run_stage_i:
        tables = tuple(t for t in tables if t not in STAGE_I_TABLES)
    uris = {t: _uri(ctx, t) for t in tables}
    if image_scope != "none":
        uris["hc_camera_frames"] = _uri(ctx, "hc_camera_frames")
    scope_fp = hashlib.sha256(json.dumps(sorted(scene_tokens)).encode()).hexdigest()
    # 只有 J 全帧才把 sweeps 计入输入指纹；none/keyframes 与此前指纹相同
    input_key = f"{manifest.get('fingerprint')}|{scope_fp}|{sensors['rollup_sha256']}"
    fingerprints = {"metadata_fingerprint": manifest.get("fingerprint"), "scene_scope_fingerprint": scope_fp,
                    "sensor_manifest_fingerprint": sensors["rollup_sha256"]}
    consistent = {"sensor_manifest_fingerprint": sensors["verified"]}
    if camera_sweeps:
        camera_sweeps["matches_index"] = bool(summary.get("camera_sweeps_match_index"))
        input_key += f"|{camera_sweeps['rollup_sha256']}"
        fingerprints["camera_sweep_manifest_fingerprint"] = camera_sweeps["rollup_sha256"]
        consistent["camera_sweep_manifest_fingerprint"] = camera_sweeps["verified"]
    links = [("hc_sensor_failures", "file_path", "hc_sensor_records", "file_path"),
             ("hc_failures", "ann_token", "hc_object_frames", "ann_token"),
             ("hc_camera_projections", "ann_token", "hc_object_frames", "ann_token"),
             ("hc_lidar_support", "ann_token", "hc_object_frames", "ann_token"),
             ("hc_candidates", "ann_token", "hc_object_frames", "ann_token"),
             ("hc_trends", "ann_token", "hc_candidates", "ann_token"),
             ("hc_events", "ann_token", "hc_trends", "ann_token"),
             ("hc_regression_clips", "ann_token", "hc_events", "ann_token")]
    if image_scope != "none":
        links += [("hc_camera_frames", "sample_data_token", "hc_sensor_index", "sample_data_token")]
    if model_chain:
        links += [("hc_event_descriptions", "ann_token", "hc_events", "ann_token"),
                  ("hc_event_embeddings", "ann_token", "hc_events", "ann_token"),
                  ("hc_query_results", "ann_token", "hc_events", "ann_token")]
    run_result = {
        "status": "ok",
        "fingerprints": {"input_fingerprint": hashlib.sha256(input_key.encode()).hexdigest(), **fingerprints},
        "fingerprints_consistent": consistent,
        "scope": {"frozen": True, "tier": tier, "scene_names_sha256": tier_spec["names_sha256"],
                  "n_scenes": len(scene_tokens)},
        "sensor_manifest": sensors,
        "camera_sweep_manifest": camera_sweeps,
        "model_chain": model_chain,
        "camera_backend": camera_backend, "native_ops": sorted(native_ops), "work_format": work_format,
        "image_scope": image_scope,
        "image_inputs_frozen": (image_scope in ("none", "keyframes")
                                or bool(camera_sweeps and camera_sweeps["formal"] and camera_sweeps["matches_index"])),
        "stages_run": [n for n, _ in stages],
        "clip_checkpoint_preexisting": bool(ctx.extra.get("clip_checkpoint_preexisting")),
        "lance_outputs": uris,
        "primary_output": "hc_events",
        "params": asdict(p),     # golden 据 near_m 等从产物独立重算应有集合
        "parent_links": [{"name": f"{c}.{ck}->{pa_}.{pk}", "child": c, "child_key": ck,
                          "parent": pa_, "parent_key": pk} for c, ck, pa_, pk in links
                         if c in uris and pa_ in uris],
    }
    if not run_stage_i:   # 只在候选里出现，v1 run_result 结构不变
        run_result.update({"pipeline_id": CORE_PIPELINE_ID, "stage_i_run": False, "candidate": True, "formal": False,
                           "formal_blockers": ["candidate_contract_unapproved"],
                           "stage_i_note": "未跑 I：hc_scene_stats / hc_regression_clips / hc_query_results 由 "
                                           "pipeline_ad_hardcase_query 读本次产出生成；本结果耗时不是 v1 的优化收益"})
    return {
        "dataset_version": manifest.get("version"), "tier": tier, "n_scenes": len(scene_tokens),
        "scene_tokens": scene_tokens, "sensor_manifest": sensors, "camera_sweep_manifest": camera_sweeps,
        "params": asdict(p),
        "partitions": partitions, "write_partitions": ctx.write_partitions, "model_chain": model_chain,
        "camera_backend": camera_backend, "native_ops": sorted(native_ops), "work_format": work_format,
        "image_scope": image_scope,
        "warmup_s": warmup_s, "stage_s": ctx.stage_s, "stage_metrics": ctx.stage_metrics,
        "total_e2e_s": total_s, "peak_rss_mb": peak_total, "counts": ctx.counts,
        "vector_index": ctx.extra.get("vector_index"),
        "tag_filter_matches": ctx.extra.get("tag_filter_matches"),
        "labeling_sheet": ctx.extra.get("labeling_sheet"),
        "summary": summary, "lance_outputs": uris, "run_result": run_result,
    }


def _full_coverage(anns, channels, cameras) -> bool:
    """每个被投影的标注恰好各有一行 6 路相机投影（缺通道不得静默缩小可见性判定的相机集合）。"""
    by: dict[str, list[str]] = {}
    for a, c in zip(anns, channels):
        by.setdefault(a, []).append(c)
    want = sorted(cameras)
    return all(sorted(v) == want for v in by.values())


def _hist(vals) -> dict[str, int]:
    h: dict[str, int] = {}
    for v in vals:
        h[str(v)] = h.get(str(v), 0) + 1
    return h


def summarize_outputs(ctx: _Ctx, *, model_chain: bool, stage_i: bool = True) -> dict[str, Any]:
    """从落盘表回读做守恒/枚举/真实性统计（离线 pyarrow，不进计时；golden 另行独立回读）。"""
    import lance
    import pyarrow as pa
    import pyarrow.compute as pc
    p = ctx.params

    def tbl(name, cols=None):
        return lance.dataset(_uri(ctx, name)).to_table(columns=cols)

    samp = lance.dataset(str(ctx.tables_dir / "sample.lance")).to_table(columns=["token", "scene_token"])
    scope_samples = samp.filter(pc.is_in(samp["scene_token"], value_set=pa.array(ctx.scene_tokens)))["token"]
    raw_sd = lance.dataset(str(ctx.tables_dir / "sample_data.lance")).to_table(columns=["sample_token", "filename"])
    in_scope_mask = pc.is_in(raw_sd["sample_token"], value_set=scope_samples)
    scope_sd_rows = int(pc.sum(in_scope_mask).as_py() or 0)
    fn_all: dict[str, int] = {}
    for f in raw_sd["filename"].to_pylist():
        fn_all[f] = fn_all.get(f, 0) + 1
    fn_scope: dict[str, int] = {}
    for f in raw_sd.filter(in_scope_mask)["filename"].to_pylist():
        fn_scope[f] = fn_scope.get(f, 0) + 1
    raw_ann = lance.dataset(str(ctx.tables_dir / "sample_annotation.lance")).to_table(columns=["sample_token"])
    in_scope_ann = int(pc.sum(pc.is_in(raw_ann["sample_token"], value_set=scope_samples)).as_py() or 0)

    rec = tbl("hc_sensor_records", ["sample_data_token", "index_status", "sensor_dt_ms", "sync_ok"]).to_pydict()
    sfail = tbl("hc_sensor_failures", ["failure_code", "health_reason"]).to_pydict()
    sc = tbl("hc_sample_context", ["sample_token", "is_turning", "ego_in_intersection", "turn_direction"]).to_pydict()
    of = tbl("hc_object_frames", ["ann_token", "quality_status", "vru_class", "dist_m", "n_visible_cams",
                                  "lidar_read_error", "lidar_pts_in_box", "num_lidar_pts",
                                  "lidarseg_vru_pts_in_box"]).to_pydict()
    fails = tbl("hc_failures", ["ann_token", "failure_code"]).to_pydict()
    proj = tbl("hc_camera_projections", ["ann_token", "cam_sd_token", "channel", "visible",
                                         "cam_file_exists"]).to_pydict()
    ls = tbl("hc_lidar_support", ["sample_token", "ann_token", "lidar_n_points"]).to_pydict()
    cand = tbl("hc_candidates", ["ann_token", "rule_near", "rule_visible", "rule_context"]).to_pydict()
    tr = tbl("hc_trends", ["ann_token", "trend_status"]).to_pydict()
    ev = tbl("hc_events", ["ann_token"]).to_pydict()
    clips = (tbl("hc_regression_clips", ["ann_token", "split", "sensor_records"]).to_pydict() if stage_i
             else None)

    q = of["quality_status"]
    ok_tokens = {t for t, s in zip(of["ann_token"], q) if s == "ok"}
    lidar_fail = {t for t, c in zip(fails["ann_token"], fails["failure_code"]) if c == LIDAR_READ_FAILURE}
    qfail = {t for t, c in zip(fails["ann_token"], fails["failure_code"]) if c != LIDAR_READ_FAILURE}
    vru_ok = {t for t, s, c, e in zip(of["ann_token"], q, of["vru_class"], of["lidar_read_error"])
              if s == "ok" and c is not None and e is None}
    near = {t for t, d in zip(of["ann_token"], of["dist_m"]) if t in vru_ok and d is not None and d < p.near_m}
    near_vis = {t for t, n in zip(of["ann_token"], of["n_visible_cams"]) if t in near and (n or 0) > 0}
    pts_per_sample: dict[str, int] = {}
    for s, n in zip(ls["sample_token"], ls["lidar_n_points"]):
        if n is not None:
            pts_per_sample[s] = int(n)
    lid = [(a, b) for a, b in zip(of["lidar_pts_in_box"], of["num_lidar_pts"]) if a is not None]
    seg = [(a, b) for a, b in zip(of["lidar_pts_in_box"], of["lidarseg_vru_pts_in_box"]) if b is not None]
    dts = sorted(d for d in rec["sensor_dt_ms"] if d is not None)
    out = {
        # A/B/C
        "n_manifest_rows": ctx.counts.get("a_inputs"),
        "scope_sample_data_rows": scope_sd_rows,
        "n_index_rows": ctx.counts.get("hc_sensor_index"),
        "n_index_duplicate_filenames_dropped": scope_sd_rows - (ctx.counts.get("hc_sensor_index") or 0),
        # 官方元数据里被多条 sample_data 引用的文件：范围内互相重复的（B 保留首次出现）/ 另一条在范围外的
        "index_duplicate_filenames_in_scope": sorted(f for f, n in fn_scope.items() if n > 1)[:20],
        "files_also_referenced_out_of_scope": sorted(f for f, n in fn_scope.items() if fn_all[f] > n)[:20],
        "index_status_breakdown": _hist(rec["index_status"]),
        "sensor_dt_ms_max": dts[-1] if dts else None,
        "sensor_dt_ms_p99": dts[int(0.99 * (len(dts) - 1))] if dts else None,
        # D
        "n_sensor_records": len(rec["index_status"]),
        "sensor_failure_breakdown": _hist(sfail["failure_code"]),
        "file_health_reasons": _hist(r for r in sfail["health_reason"] if r is not None),
        "n_sensor_ok": ctx.counts.get("d_sensor_ok"),
        "sensor_records_unique": len(set(rec["sample_data_token"])) == len(rec["sample_data_token"]),
        "in_scope_annotation_rows": in_scope_ann,
        "n_object_frames": len(q),
        "n_duplicate_annotations": in_scope_ann - len(q),
        "object_frames_unique": len(set(of["ann_token"])) == len(q),
        "quality_breakdown": _hist(q),
        # E
        "n_samples": len(sc["sample_token"]),
        "n_turning_samples": sum(1 for x in sc["is_turning"] if x),
        "n_intersection_samples": sum(1 for x in sc["ego_in_intersection"] if x),
        "turn_direction_breakdown": _hist(sc["turn_direction"]),
        "n_projection_rows": len(proj["ann_token"]),
        "projection_pairs_unique": len(set(zip(proj["ann_token"], proj["cam_sd_token"]))) == len(proj["ann_token"]),
        "projection_covers_ok": set(proj["ann_token"]) == ok_tokens,
        "projection_full_camera_coverage": _full_coverage(proj["ann_token"], proj["channel"], p.cameras),
        "n_lidar_support_rows": len(ls["ann_token"]),
        "lidar_support_covers_ok": set(ls["ann_token"]) == ok_tokens,
        "lidar_points_read": int(sum(pts_per_sample.values())),
        "n_lidar_read_failures": len(lidar_fail),
        "lidar_vs_annotation_exact": sum(1 for a, b in lid if a == b),
        "lidar_vs_annotation_total": len(lid),
        "lidarseg_available": bool(seg),
        "lidarseg_vru_pts_total": sum(b for _, b in seg),
        "lidar_pts_in_box_total_with_seg": sum(a for a, _ in seg),
        "failure_breakdown": _hist(fails["failure_code"]),
        "ok_xor_failure_ok": (ok_tokens.isdisjoint(qfail) and len(ok_tokens) + len(qfail) == len(q)
                              and len(fails["ann_token"]) == len(set(fails["ann_token"]))),
        "lidar_failures_subset_ok": lidar_fail <= ok_tokens,
        # F
        "funnel": {"n_vru_ok": len(vru_ok), "n_near": len(near), "n_near_visible": len(near_vis),
                   "n_candidates": len(cand["ann_token"])},
        "candidates_subset_near_visible": set(cand["ann_token"]) <= near_vis,
        "candidates_all_rules": all(a and b and c for a, b, c in zip(
            cand["rule_near"], cand["rule_visible"], cand["rule_context"])),
        # G
        "n_trends": len(tr["ann_token"]),
        "trends_eq_candidates": set(tr["ann_token"]) == set(cand["ann_token"]),
        "trend_breakdown": _hist(tr["trend_status"]),
        "n_events": len(ev["ann_token"]),
        "events_eq_approaching": set(ev["ann_token"]) == {t for t, s in zip(tr["ann_token"], tr["trend_status"])
                                                          if s == "approaching"},
    }
    if stage_i:   # I（v1 默认）；core 候选不跑 I，这三项不出现，避免把“没跑”写成 0
        out.update({"n_regression_clips": len(clips["ann_token"]),
                    "clip_split_breakdown": _hist(clips["split"]),
                    "clips_have_sensor_records": all(x for x in clips["sensor_records"])})
    if ctx.image_scope != "none":
        # J：应解码的相机帧 = 本档索引里的相机记录（keyframes 档只取关键帧）；读/解码失败不得静默
        idx = tbl("hc_sensor_index", ["sample_data_token", "filename", "modality", "is_key_frame"]).to_pydict()
        want = {t for t, m, k in zip(idx["sample_data_token"], idx["modality"], idx["is_key_frame"])
                if m == "camera" and (k or ctx.image_scope == "all")}
        cf = tbl("hc_camera_frames", ["sample_data_token", "image_ok"]).to_pydict()
        out.update({
            "image_scope": ctx.image_scope,
            "n_camera_frames": len(cf["sample_data_token"]),
            "n_expected_camera_frames": len(want),
            "camera_frames_complete": (set(cf["sample_data_token"]) == want
                                       and len(cf["sample_data_token"]) == len(want)),
            "n_image_failed": sum(1 for x in cf["image_ok"] if not x),
        })
        if ctx.camera_sweep_jsonl:
            # 冻结的 sweeps 必须正好是 J 实际读的非关键帧：两边各算一次，口径漂移在这里暴露
            frozen = {json.loads(x)["path"] for x in ctx.camera_sweep_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()}
            out["camera_sweeps_match_index"] = frozen == {
                f for f, m, k in zip(idx["filename"], idx["modality"], idx["is_key_frame"]) if m == "camera" and not k}
    if model_chain:
        de = tbl("hc_event_descriptions", ["ann_token", "description"]).to_pydict()
        em = lance.dataset(_uri(ctx, "hc_event_embeddings"))
        out.update({
            "n_descriptions": len(de["ann_token"]),
            "descriptions_nonempty": all(bool(d) for d in de["description"]),
            "n_embeddings": em.count_rows(),
            "embedding_type": str(em.schema.field("embedding").type),
        })
        if stage_i:
            qr = tbl("hc_query_results", ["query_name", "tag_match"]).to_pydict()
            out.update({
                "n_query_results": len(qr["query_name"]),
                "query_tag_match_rate": {n: round(sum(1 for x, m in zip(qr["query_name"], qr["tag_match"])
                                                      if x == n and m) / max(1, qr["query_name"].count(n)), 3)
                                         for n in sorted(set(qr["query_name"]))},
            })
    return out
