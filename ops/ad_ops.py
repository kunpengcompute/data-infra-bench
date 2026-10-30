"""真实 AD / nuScenes CPU 算子（ad_sensor_align / ad_index）。

完全仿真业务口径：基于真实 nuScenes metadata（sample_data / calibrated_sensor /
sensor / ego_pose 等 JSON 表）对传感器文件做 sample/sensor/timestamp 对齐与样本索引。
纯 CPU 负载（JSON 表加载 + 字典 join + 路径校验），不引 nuscenes-devkit 重依赖。

受 env 门控 `VOLC_REAL_AD_OPS=1`（与 VOLC_REAL_PDF_OPS / VOLC_FAKE_GPU_OPS 同范式）。

单列链式数据流约定（input field=file_path = 单个 sensor 文件路径）：
- `ad_sensor_align_mapper(file_path) -> json`：按文件 basename 在 sample_data 索引中查到
  sample_token / channel / timestamp / ego_pose，输出对齐后的 JSON 记录。
- `ad_index_mapper(json)           -> json`：补 index_status + 文件存在校验，产出可回读样本索引。

metadata 根目录解析顺序：参数 nusc_root → env VOLC_NUSC_ROOT →
`$VOLC_DE_BENCH_ROOT/raw/extracted/nuscenes`。其下递归找 `sample_data.json` 定位 metadata 目录。
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable


def _rss_mb() -> float:
    """当前进程 RSS(MB)；读 /proc/self/status VmRSS，取不到返回 -1。"""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return -1.0


# P-4 AD 反扩展诊断（设计裁定 2026-07-22）：验证"每 worker 各自解析整份 nuScenes metadata"假设。
# _load_nusc_index 是**进程级** @lru_cache，故每个 Ray worker 进程首次调用都会真加载一次。
# 门控 VOLC_AD_DIAG=1 时，每次真加载**追加**一行 JSON 到 VOLC_AD_DIAG_FILE（默认 /tmp/ad_load_diag.jsonl），
# 记 pid/本进程内加载序号/加载耗时/索引条目数/加载前后 RSS。跨 worker 统计=wc -l：
# 若加载次数随 into_partitions 增长 → 假设坐实（冗余加载吃爆并行度）。O_APPEND 小行原子写，多进程安全。
_AD_DIAG_LOADS_THIS_PROC = 0


def _ad_diag_emit(t_load_s: float, n_entries: int, rss_before: float, rss_after: float) -> None:
    if not os.environ.get("VOLC_AD_DIAG"):
        return
    global _AD_DIAG_LOADS_THIS_PROC
    _AD_DIAG_LOADS_THIS_PROC += 1
    rec = {
        "pid": os.getpid(),
        "load_seq_in_proc": _AD_DIAG_LOADS_THIS_PROC,
        "t_load_s": round(t_load_s, 4),
        "n_entries": n_entries,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 1) if rss_before >= 0 and rss_after >= 0 else -1,
    }
    path = os.environ.get("VOLC_AD_DIAG_FILE", "/tmp/ad_load_diag.jsonl")
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _resolve_nusc_root(nusc_root: str | None) -> str:
    if nusc_root:
        return nusc_root
    env = os.environ.get("VOLC_NUSC_ROOT", "").strip()
    if env:
        return env
    de = os.environ.get("VOLC_DE_BENCH_ROOT", "").strip()
    if de:
        return str(Path(de) / "raw" / "extracted" / "nuscenes")
    return ""


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def _load_nusc_index(nusc_root: str) -> dict[str, dict[str, Any]]:
    """加载 nuScenes metadata，构建 basename(sensor 文件) -> 对齐记录 的索引。

    缺 metadata 时返回空索引（align 时记 aligned=False，由 index 标 unmatched，不静默假成功）。
    """
    root = Path(nusc_root) if nusc_root else None
    if not root or not root.exists():
        return {}
    hits = list(root.rglob("sample_data.json"))
    if not hits:
        return {}
    meta_dir = hits[0].parent
    # P-4 诊断：记这次真加载的进程/耗时/RSS（@lru_cache 下每进程首调各触发一次）
    _rss_before = _rss_mb()
    _t0 = time.perf_counter()

    def _load(name: str) -> list[dict[str, Any]]:
        p = meta_dir / name
        return _read_json(p) if p.is_file() else []

    sample_data = _load("sample_data.json")
    calibrated = {c["token"]: c for c in _load("calibrated_sensor.json")}
    sensors = {s["token"]: s for s in _load("sensor.json")}
    ego_poses = {e["token"]: e for e in _load("ego_pose.json")}

    index: dict[str, dict[str, Any]] = {}
    for sd in sample_data:
        fname = sd.get("filename", "")
        if not fname:
            continue
        base = os.path.basename(fname)
        calib = calibrated.get(sd.get("calibrated_sensor_token", ""), {})
        sensor = sensors.get(calib.get("sensor_token", ""), {})
        ego = ego_poses.get(sd.get("ego_pose_token", ""), {})
        index[base] = {
            "sample_token": sd.get("sample_token"),
            "channel": sensor.get("channel"),
            "modality": sensor.get("modality"),
            "timestamp": sd.get("timestamp") or ego.get("timestamp"),
            "ego_translation": ego.get("translation"),
            "fileformat": sd.get("fileformat"),
        }
    _ad_diag_emit(time.perf_counter() - _t0, len(index), _rss_before, _rss_mb())
    return index


def nusc_rel_key(path: Any) -> str:
    """从(绝对)sensor 文件路径提取 nuScenes 相对 join 键(samples/sweeps 起的部分)。

    与 sample_data.filename(如 samples/CAM_FRONT/xxx.jpg)对齐——**用相对路径而非 basename**
    做 join 键：全量 nuScenes 下 basename 会在 samples/ 与 sweeps/ 撞名(实测 10 处冲突)，
    相对路径含 samples|sweeps/CHANNEL 前缀故唯一。找不到锚点回退 basename(合成/异常路径兜底)。
    """
    p = str(path or "")
    for anchor in ("samples/", "sweeps/"):
        i = p.find(anchor)
        if i >= 0:
            return p[i:]
    return os.path.basename(p)


def iter_nusc_index_records(nusc_root: str):
    """产出 nuScenes 对齐索引的**逐行记录**（供 build_nusc_index_lance.py 建列式 Lance 表）。

    与 _load_nusc_index 同一解析口径，但**不在内存里堆 263 万条 dict**：逐条 yield，
    调用方直接写 Lance（mmap 列存，Daft join 时只物化命中行）。这是 P-4 反扩展修复的
    数据侧——把"每分区重建 7GB dict"换成"一次建表 + join"。basename 为 join 键。
    ego_translation 存为 JSON 字符串（Lance 列 schema 简单、与 ad_index_json 字符串口径一致）。
    """
    root = Path(nusc_root) if nusc_root else None
    if not root or not root.exists():
        return
    hits = list(root.rglob("sample_data.json"))
    if not hits:
        return
    meta_dir = hits[0].parent

    def _load(name: str) -> list[dict[str, Any]]:
        p = meta_dir / name
        return _read_json(p) if p.is_file() else []

    calibrated = {c["token"]: c for c in _load("calibrated_sensor.json")}
    sensors = {s["token"]: s for s in _load("sensor.json")}
    ego_poses = {e["token"]: e for e in _load("ego_pose.json")}
    for sd in _load("sample_data.json"):
        fname = sd.get("filename", "")
        if not fname:
            continue
        calib = calibrated.get(sd.get("calibrated_sensor_token", ""), {})
        sensor = sensors.get(calib.get("sensor_token", ""), {})
        ego = ego_poses.get(sd.get("ego_pose_token", ""), {})
        ego_t = ego.get("translation")
        yield {
            "filename": fname,                      # 相对路径(samples/CHANNEL/xxx)——唯一 join 键
            "basename": os.path.basename(fname),     # 仅参考:全量 nuScenes 下 basename 会撞(samples/sweeps 同名)
            "sample_token": sd.get("sample_token"),
            "channel": sensor.get("channel"),
            "modality": sensor.get("modality"),
            "timestamp": sd.get("timestamp") or ego.get("timestamp"),
            "ego_translation_json": json.dumps(ego_t, ensure_ascii=False) if ego_t is not None else None,
            "fileformat": sd.get("fileformat"),
            "sample_data_token": sd.get("token"),   # 关系键(AD hardcase B 阶段索引与本脚本逐行比对用)
            "is_key_frame": bool(sd.get("is_key_frame")),
        }


def dj_ad_sensor_align_real(
    file_path: str,
    *,
    nusc_root: str | None = None,
    **_: object,
) -> str:
    """按 sensor 文件 basename 在 nuScenes sample_data 索引中对齐，输出 JSON 记录。"""
    root = _resolve_nusc_root(nusc_root)
    index = _load_nusc_index(root)
    if not index:
        # D2：core AD 需真实 nuScenes metadata；整表缺失=配置缺，loud fail（不静默 aligned=False）。
        raise RuntimeError(
            f"nuScenes metadata 未找到（root={root!r}）；core ad_sensor_align 需真实 nuScenes "
            "（设 VOLC_NUSC_ROOT / 放 raw/extracted/nuscenes 下的 *.json，缺则 loud fail）。"
        )
    base = os.path.basename(str(file_path)) if file_path else ""
    rec = index.get(base)
    if not rec:
        return json.dumps(
            {"file_path": str(file_path), "sample_token": None, "channel": None,
             "timestamp": None, "aligned": False},
            ensure_ascii=False,
        )
    return json.dumps(
        {
            "file_path": str(file_path),
            "sample_token": rec["sample_token"],
            "channel": rec["channel"],
            "modality": rec.get("modality"),
            "timestamp": rec["timestamp"],
            "ego_translation": rec.get("ego_translation"),
            "aligned": True,
        },
        ensure_ascii=False,
    )


# 样本索引 JSON 的稳定契约键（设计裁定 2026-07-22 裁定②）：不论对齐命中与否，
# ad_index_json 都必含这些键，缺则填 None，保证 golden 可按稳定 schema 回读校验。
AD_INDEX_REQUIRED_KEYS = (
    "file_path", "sample_token", "channel", "modality",
    "timestamp", "aligned", "file_exists", "index_status",
)
# index_status 允许的枚举值（其余一律视为非法）。
AD_INDEX_STATUS_ENUM = ("indexed", "unmatched", "missing_file")


def assemble_ad_index_json(
    file_path: Any, sample_token: Any, channel: Any, modality: Any,
    timestamp: Any, aligned: Any,
) -> str:
    """由对齐字段**统一组装** ad_index_json（八键固定顺序 + file_exists + index_status）。

    mapper 路径(dj_ad_index_real)与 join 路径(pipeline_builder ad_index_lookup_join)**共用本函数**，
    保证语义/枚举/空值/字段顺序完全一致（设计裁定 2026-07-22 调整④）。dict 按插入序 = 固定字段序。
    index_status: 文件不存在→missing_file；对齐命中(aligned 且有 sample_token)→indexed；否则→unmatched。
    """
    exists = bool(file_path and os.path.exists(str(file_path)))
    if not exists:
        status = "missing_file"
    elif aligned and sample_token:
        status = "indexed"
    else:
        status = "unmatched"
    rec = {
        "file_path": file_path,
        "sample_token": sample_token,
        "channel": channel,
        "modality": modality,
        "timestamp": timestamp,
        "aligned": bool(aligned),
        "file_exists": exists,
        "index_status": status,
    }
    return json.dumps(rec, ensure_ascii=False)


def dj_ad_index_real(payload: str, **_: object) -> str:
    """mapper 路径的样本索引 JSON：解析 align 输出 → 共用 assemble 组装（稳定 schema）。"""
    try:
        rec = json.loads(payload)
        if not isinstance(rec, dict):
            raise ValueError
    except Exception:
        rec = {"file_path": str(payload)}
    return assemble_ad_index_json(
        rec.get("file_path"), rec.get("sample_token"), rec.get("channel"),
        rec.get("modality"), rec.get("timestamp"), rec.get("aligned"),
    )


MapperFn = Callable[[str], str]

# 真实 AD 算子注册表；由 VOLC_REAL_AD_OPS 门控在 dispatch 处覆盖 spec_stub 占位。
AD_REAL_MAPPER_REGISTRY: dict[str, MapperFn] = {
    "ad_sensor_align_mapper": dj_ad_sensor_align_real,
    "ad_index_mapper": dj_ad_index_real,
}
