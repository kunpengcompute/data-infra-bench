"""AD 视频入湖任务 pipeline_ad_video_rosbag_ingest：rosbag → H.265 码流 + 帧索引 → Lance（A–E）。

  A 录制输入冻结   bag 清单（计时窗口外按 sha 复核，rollup 与已提交分档一致才算正式输入）
  B rosbag 解析    rosbags UDF 按 bag 一行解出相机 topic 的消息 → explode 成每帧一行（packet 字节）
  C 码流重组索引   Daft 原生窗口：流内帧序号、字节 offset 累积、GOP 编号与起止 offset；NAL 判型小 UDF；
                   每条流写一个 Annex-B 码流文件 stream.bin（组内按帧序号拼接）
  D 质检与关联     Daft join nuScenes sample_data（camera + 时间戳）得到 sample_token；帧级/流级质检 → 失败码；
                   派生时间戳（来自 rosbag 消息时间，不是码流原生 PTS）
  E 写入 Lance     ad_video_frames（帧索引，dataloader 唯一查询入口）、ad_video_streams（可搬运 catalog：
                   相对 stream_key + sha + 字节数）、ad_video_failures

stream.bin 在表里只记相对 stream_key（相对入湖输出目录），不写 blob 列：Lance 7.0 的外部 blob 引用只能是
本机绝对 URI，写进来就把输入钉死在生产机路径上。dataloader 在计时外按 stream_root/stream_key 建本机 blob
绑定表再走 Lance BlobFile；跨机器复用同一份冻结输入靠 stream_key + 文件字节数 + 文件 sha。

跑完在计时窗口外算入湖门禁（守恒 / 码流与编码器原始输出逐字节一致 / offset 连续 / GOP 结构 / 派生时间戳 /
关键帧数 / 必需列），结果进 metrics 与 run_result；任一门禁不过，CLI 退出码非零。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from runner.ad_video_common import (MSGTYPE, bag_rollup, default_stream_root, describe_au, load_video_tier,
                                    sha256_file, sha256_files, stream_file, stream_key_for, topic_for)

DEFAULT_TIERS_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ad_video_tiers.json"
OUTPUT_TABLES = ("ad_video_frames", "ad_video_streams", "ad_video_failures")
WORK_TABLES = ("b_packets", "c_frames", "c_streams", "d_frames")
# 帧级原因码（该帧自身有问题）+ 流级原因码（整条流不可按 GOP 索引）。索引以流为单位：一条流里只要有一帧
# 不合格，整条流拒收——坏帧记自己的原因码（scope=frame），同流其余帧记 stream_rejected（scope=stream），
# 这样帧表里留下的每条流都完整、offset 连续，dataloader 读到的 GOP 区间不会有洞。
FAIL_CODES = ("unmatched_sample_data", "duplicate_frame", "bad_nal", "open_gop", "missing_param_sets",
              "bad_gop_structure", "param_set_change", "stream_rejected")
CLOCK_DOMAIN = "msg_stamp"
TIME_BASE = "1/1000000"
PTS_RULE = "(msg_stamp_ns - stream_first_msg_stamp_ns) // 1000"
FRAME_COLUMNS = ("clip_id", "camera_id", "stream_id", "frame_seq_id", "gop_id", "gop_start_offset",
                 "gop_end_offset", "stream_offset", "stream_size", "frame_offset_from_keyframe", "is_keyframe",
                 "timestamp_ns", "log_time_ns", "clock_domain", "derived_pts", "derived_dts", "time_base",
                 "pts_rule", "sample_data_token", "sample_token", "codec", "codec_config_sha", "width", "height")
STREAM_COLUMNS = ("stream_id", "clip_id", "camera_id", "stream_key", "stream_sha256", "stream_bytes",
                  "n_frames", "n_gops", "codec", "codec_config_sha", "width", "height", "status")


# ============================================================================ 输入冻结（计时窗口外）
def verify_bags(bag_dir: Path, tier: dict[str, Any], mode: str = "sha") -> dict[str, Any]:
    """按 bag_manifest 复核每个 bag 的字节数（mode=size）或 sha256（mode=sha）；rollup 对上已提交值才算冻结。

    已冻结而 rollup 对不上 = 输入被换，直接失败；分档尚未冻结（rollup=null）时照常跑，但 formal=false（仅诊断）。
    例外：分档配置 freeze_on_first_build=true（尚无任何机器建过该档）时，本次 bag 的 rollup 即确立冻结值，
    formal 照常判定，结果标 freeze_state=first_build；该值须随后写回配置，之后的运行按它核对。
    """
    mpath = bag_dir / "bag_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"{mpath} 不存在；先跑 scripts/data/build_nusc_h265_rosbag.py --tier {tier['tier']}")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man.get("names_sha256") != tier["names_sha256"]:
        raise ValueError(f"{mpath} 的 scene 范围与分档 {tier['tier']} 不符（names_sha256 不同）")
    root = bag_dir.parent
    bad, to_hash = [], []
    for b in man["bags"]:
        p = root / b["rel_path"]
        if not p.is_file():
            bad.append({"bag": b["name"], "problem": "missing"})
        elif p.stat().st_size != b["bytes"]:
            bad.append({"bag": b["name"], "problem": "size", "want": b["bytes"], "got": p.stat().st_size})
        elif mode == "sha":
            to_hash.append((b, p))
    for (b, _), sha in zip(to_hash, sha256_files([p for _, p in to_hash])):
        if sha != b["sha256"]:
            bad.append({"bag": b["name"], "problem": "sha256"})
    if bad:
        raise ValueError(f"bag 复核失败（不缩小范围、不跳过）：{bad[:5]}")
    rollup = bag_rollup(man["bags"])
    frozen = tier.get("bag_rollup_sha256")
    if frozen and frozen != rollup:
        raise ValueError(f"分档 {tier['tier']} 已冻结 bag rollup={frozen[:16]}…，现有 bag rollup={rollup[:16]}…；"
                         f"输入被换，拒绝运行")
    first = bool(tier.get("freeze_on_first_build")) and not frozen
    state = "frozen" if frozen else ("first_build" if first else "unfrozen")
    return {"mode": mode, "n_bags": len(man["bags"]), "rollup_sha256": rollup, "frozen_rollup_sha256": frozen,
            "freeze_state": state, "verified": True, "formal": bool(frozen or first) and mode == "sha", "manifest": man}


# ============================================================================ 计划 + 执行
@dataclass
class _Ctx:
    tables_dir: Path
    bag_dir: Path
    out_dir: Path
    tier: dict[str, Any]
    scene_tokens: list[str]
    bags: list[dict[str, Any]]
    meter: Any
    is_ray: bool = False
    partitions: int | None = None
    stage_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    stage_rows: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


def _uri(ctx: _Ctx, name: str) -> str:
    if name in WORK_TABLES:
        return str(ctx.out_dir / "_work" / f"{name}.parquet")
    return str(ctx.out_dir / f"{name}.lance")


def _write(ctx: _Ctx, df, name: str) -> int:
    import daft
    import lance
    p = Path(_uri(ctx, name))
    if p.exists():
        shutil.rmtree(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if name in WORK_TABLES:
        df.write_parquet(str(p), write_mode="overwrite")
        if not (p.exists() and any(p.rglob("*.parquet"))):   # 空结果也留一份可读 schema
            import pyarrow as pa
            import pyarrow.parquet as pq
            p.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_batches([], schema=df.schema().to_pyarrow_schema()), str(p / "empty.parquet"))
        n = daft.read_parquet(str(p)).count_rows()
    else:
        df.write_lance(str(p), mode="create")
        ds = lance.dataset(str(p))
        n = ds.count_rows()
        if ctx.is_ray and n and len(ds.get_fragments()) > 1:   # Ray 下 join 后每个上游小块各写一片，合并后再交给下游
            ds.optimize.compact_files(target_rows_per_fragment=n)
    ctx.counts[name] = n
    print(f"[ad-video-ingest] wrote {name}: rows={n} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return n


def _back(ctx: _Ctx, name: str):
    import daft
    p = _uri(ctx, name)
    df = daft.read_parquet(p) if name in WORK_TABLES else daft.read_lance(p)
    return df.into_partitions(ctx.partitions) if ctx.partitions else df


class _Stage:
    def __init__(self, ctx: _Ctx, name: str):
        self.ctx, self.name = ctx, name

    def __enter__(self):
        print(f"[ad-video-ingest] stage {self.name} start", flush=True)
        self.ctx.meter.reset_peak()
        self.cpu0 = self.ctx.meter.cpu_s()
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        wall = time.perf_counter() - self.t0
        cpu1 = self.ctx.meter.cpu_s()
        rows = self.ctx.stage_rows.get(self.name)
        self.ctx.stage_metrics[self.name] = {
            "wall_s": round(wall, 3),
            "cpu_s": None if self.cpu0 is None or cpu1 is None else round(cpu1 - self.cpu0, 3),
            "peak_rss_mb": self.ctx.meter.peak_mb(),
            "rows_processed": rows,
            "rows_per_s": round(rows / wall, 1) if rows is not None and wall > 0 else None,
        }


# ---------------------------------------------------------------------------- UDF
def _make_udfs(cameras: tuple[str, ...]):
    import daft
    from daft import DataType as T

    pkt_t = T.struct({"camera_id": T.string(), "topic": T.string(), "msg_stamp_ns": T.int64(),
                      "log_time_ns": T.int64(), "video_format": T.string(), "packet": T.binary()})
    topics = {topic_for(c): c for c in cameras}

    @daft.func(return_dtype=T.list(pkt_t))
    def extract_bag(bag_path: str):
        """B：一个 bag → 相机 topic 的全部消息（每条消息一帧）。消息类型或格式不符直接报错，不静默丢。"""
        from rosbags.highlevel import AnyReader
        out = []
        with AnyReader([Path(bag_path)]) as r:
            conns = [c for c in r.connections if c.topic in topics]
            missing = set(topics) - {c.topic for c in conns}
            if missing:
                raise ValueError(f"{bag_path} 缺相机 topic：{sorted(missing)}")
            for c in conns:
                if c.msgtype != MSGTYPE:
                    raise ValueError(f"{bag_path} {c.topic} 消息类型 {c.msgtype}，期望 {MSGTYPE}")
            for conn, t_ns, raw in r.messages(connections=conns):
                m = r.deserialize(raw, conn.msgtype)
                out.append({"camera_id": topics[conn.topic], "topic": conn.topic,
                            "msg_stamp_ns": int(m.timestamp.sec) * 1_000_000_000 + int(m.timestamp.nanosec),
                            "log_time_ns": int(t_ns), "video_format": m.format, "packet": bytes(m.data)})
        return out

    nal_t = T.struct({"is_irap": T.bool(), "is_idr": T.bool(), "has_cra": T.bool(), "has_leading": T.bool(),
                      "has_param_sets": T.bool(), "n_vcl": T.int64(), "codec_config_sha": T.string(),
                      "nal_types": T.list(T.int64())})

    @daft.func(return_dtype=nal_t)
    def describe_packet(packet: bytes):
        """C：一帧的 NAL 判型（起始码切分 + NAL 头 6 比特类型），与生成脚本共用 runner.ad_video_common。"""
        d = describe_au(packet)
        return {k: d[k] for k in ("is_irap", "is_idr", "has_cra", "has_leading", "has_param_sets", "n_vcl",
                                  "codec_config_sha", "nal_types")}

    stream_t = T.struct({"stream_sha256": T.string(), "stream_bytes": T.int64()})

    @daft.func(return_dtype=stream_t)
    def write_stream(path: str, items: list):
        """C：一条流的全部帧按 frame_seq_id 拼成 Annex-B 码流文件，返回 sha256 与字节数。"""
        items = sorted(items, key=lambda x: x["frame_seq_id"])
        if [x["frame_seq_id"] for x in items] != list(range(len(items))):
            raise AssertionError(f"{path} 帧序号不连续")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        h, n = hashlib.sha256(), 0
        with open(p, "wb") as f:
            for x in items:
                f.write(x["packet"])
                h.update(x["packet"])
                n += len(x["packet"])
        return {"stream_sha256": h.hexdigest(), "stream_bytes": n}

    return {"extract_bag": extract_bag, "describe_packet": describe_packet, "write_stream": write_stream}


# ---------------------------------------------------------------------------- 阶段
def _a_read(ctx: _Ctx):
    import daft
    rows = [{"clip_id": b["scene_token"], "scene_name": b["scene_name"],
             "bag_path": str((ctx.bag_dir.parent / b["rel_path"]).resolve()), "bag_bytes": b["bytes"],
             "bag_sha256": b["sha256"]} for b in ctx.bags]
    ctx.stage_rows["a_read"] = len(rows)
    return daft.from_pylist(rows)


def _b_extract(ctx: _Ctx, bags, udfs) -> None:
    from daft import col
    if ctx.is_ray:   # 小表按 bag 数铺开，每个 bag 一个任务并行解析
        bags = bags.into_partitions(max(1, len(ctx.bags)))
    pk = (bags.with_column("m", udfs["extract_bag"](col("bag_path")))
          .explode("m").select("clip_id", col("m").unnest()))
    ctx.stage_rows["b_extract"] = _write(ctx, pk, "b_packets")


def _c_index(ctx: _Ctx, udfs) -> None:
    import daft
    import daft.functions as F
    from daft import DataType as T
    from daft import Window, col
    p = _back(ctx, "b_packets")
    p = p.with_column("stream_id", col("clip_id") + daft.lit("/") + col("camera_id"))
    w = Window().partition_by("stream_id").order_by("msg_stamp_ns")
    cum = w.rows_between(Window.unbounded_preceding, Window.current_row)
    p = p.with_columns({
        "frame_seq_id": (F.row_number().over(w) - 1).cast(T.int64()),
        "stream_size": F.length(col("packet")).cast(T.int64()),
        "nal": udfs["describe_packet"](col("packet")),
    })
    p = p.with_columns({"stream_offset": col("stream_size").sum().over(cum) - col("stream_size"),
                        "is_irap": col("nal")["is_irap"]})
    p = p.with_column("gop_id", col("is_irap").cast(T.int64()).sum().over(cum) - 1)
    wg = Window().partition_by("stream_id", "gop_id")
    p = p.with_columns({
        "gop_start_offset": col("stream_offset").min().over(wg),
        "gop_end_offset": (col("stream_offset") + col("stream_size")).max().over(wg),
        "gop_first_seq": col("frame_seq_id").min().over(wg),
        "gop_len": col("frame_seq_id").count().over(wg),
        "last_gop_id": col("gop_id").max().over(Window().partition_by("stream_id")),
        "stream_first_ns": col("msg_stamp_ns").min().over(Window().partition_by("stream_id")),
    })
    p = p.with_column("frame_offset_from_keyframe", col("frame_seq_id") - col("gop_first_seq"))
    ctx.stage_rows["c_index"] = _write(ctx, p, "c_frames")
    # 每条流一个码流文件：组内按帧序号拼接（UDF 内排序，不依赖 agg_list 顺序）
    s = (_back(ctx, "c_frames")
         .groupby("stream_id")
         .agg(col("clip_id").any_value(), col("camera_id").any_value(),
              F.to_struct(col("frame_seq_id"), col("packet")).list_agg().alias("items"),
              col("frame_seq_id").count().alias("n_frames"), col("gop_id").max().alias("max_gop_id")))
    s = s.with_column("stream_key", daft.lit("streams/") + col("clip_id") + daft.lit("/") + col("camera_id")
                      + daft.lit(".bin"))
    s = s.with_column("path", daft.lit(str(ctx.out_dir.resolve()) + "/") + col("stream_key"))
    s = s.with_column("w", udfs["write_stream"](col("path"), col("items"))).exclude("items", "path")
    s = s.select("stream_id", "clip_id", "camera_id", "stream_key", "n_frames",
                 (col("max_gop_id") + 1).alias("n_gops"), col("w").unnest())
    _write(ctx, s, "c_streams")


def _scope_camera_meta(ctx: _Ctx):
    """nuScenes sample_data ∩ 范围内 scene ∩ 相机通道 → (clip_id, camera_id, timestamp_us, …)。"""
    import daft
    from daft import col
    read = lambda n: daft.read_lance(str(ctx.tables_dir / f"{n}.lance"))
    sd = read("sample_data").select(col("token").alias("sample_data_token"), "sample_token",
                                    "calibrated_sensor_token", col("timestamp").alias("timestamp_us"),
                                    "is_key_frame", "width", "height")
    cs = read("calibrated_sensor").select(col("token").alias("calibrated_sensor_token"), "sensor_token")
    sen = read("sensor").select(col("token").alias("sensor_token"), col("channel").alias("camera_id"))
    smp = read("sample").select(col("token").alias("sample_token"), col("scene_token").alias("clip_id"))
    return (sd.join(cs, on="calibrated_sensor_token").join(sen, on="sensor_token")
            .where(col("camera_id").is_in(list(ctx.tier["cameras"])))
            .join(smp, on="sample_token").where(col("clip_id").is_in(ctx.scene_tokens))
            .exclude("calibrated_sensor_token", "sensor_token"))


def _d_quality(ctx: _Ctx) -> None:
    import daft
    import daft.functions as F
    from daft import DataType as T
    from daft import Window, col
    gop = int(ctx.tier["encoder"]["gop_size"])
    f = _back(ctx, "c_frames").exclude("packet")
    f = f.with_column("timestamp_us", col("msg_stamp_ns") // 1000)
    f = f.join(_scope_camera_meta(ctx), on=["clip_id", "camera_id", "timestamp_us"], how="left")
    f = f.with_column("n_same_ts", col("frame_seq_id").count().over(Window().partition_by("stream_id", "msg_stamp_ns")))
    nal = col("nal")
    null_s = daft.lit(None).cast(T.string())
    frame_code = (F.when(col("sample_data_token").is_null(), daft.lit("unmatched_sample_data"))
                  .when(col("n_same_ts") > 1, daft.lit("duplicate_frame"))
                  .when(nal["n_vcl"] == 0, daft.lit("bad_nal"))
                  .when(nal["has_cra"] | nal["has_leading"], daft.lit("open_gop"))
                  .when(nal["is_irap"] & ~(nal["is_idr"] & nal["has_param_sets"]), daft.lit("missing_param_sets"))
                  .otherwise(null_s))
    bad_gop = ((col("gop_id") < 0) | (col("gop_len") > gop)
               | ((col("gop_len") != gop) & (col("gop_id") != col("last_gop_id")))
               | ((col("frame_offset_from_keyframe") == 0) != col("is_irap")))
    f = f.with_column("frame_code", frame_code)
    per_stream = (f.with_columns({"_bad_gop": bad_gop.cast(T.int64()),
                                  "_bad_frame": col("frame_code").not_null().cast(T.int64()),
                                  "_cfg": F.when(nal["is_irap"], nal["codec_config_sha"]).otherwise(null_s)})
                  .groupby("stream_id")
                  .agg(col("_bad_gop").sum().alias("_n_bad_gop"), col("_bad_frame").sum().alias("_n_bad_frame"),
                       col("_cfg").count_distinct().alias("_n_cfg"),
                       col("_cfg").any_value(ignore_nulls=True).alias("stream_codec_config_sha")))
    f = f.join(per_stream, on="stream_id", how="left")
    stream_code = (F.when(col("_n_bad_gop") > 0, daft.lit("bad_gop_structure"))
                   .when(col("_n_cfg") > 1, daft.lit("param_set_change"))
                   .when(col("_n_bad_frame") > 0, daft.lit("stream_rejected")).otherwise(null_s))
    f = f.with_columns({"fail_code": F.coalesce(col("frame_code"), stream_code),
                        "failure_scope": F.when(col("frame_code").not_null(), daft.lit("frame"))
                        .when(stream_code.not_null(), daft.lit("stream")).otherwise(null_s)})
    f = f.with_columns({
        "timestamp_ns": col("msg_stamp_ns"),
        "clock_domain": daft.lit(CLOCK_DOMAIN),
        "derived_pts": (col("msg_stamp_ns") - col("stream_first_ns")) // 1000,
        "time_base": daft.lit(TIME_BASE),
        "pts_rule": daft.lit(PTS_RULE),
        "is_keyframe": col("is_irap"),
        "sample_token": F.when(col("is_key_frame"), col("sample_token")).otherwise(null_s),
        "codec": daft.lit("hevc"),
        "codec_config_sha": col("stream_codec_config_sha"),
    })
    f = f.with_column("derived_dts", col("derived_pts"))
    ctx.stage_rows["d_quality"] = _write(ctx, f, "d_frames")
    fails = (_back(ctx, "d_frames").where(col("fail_code").not_null())
             .select("clip_id", "camera_id", "stream_id", "frame_seq_id", "timestamp_ns", "fail_code",
                     "failure_scope"))
    _write(ctx, fails, "ad_video_failures")


def _e_write(ctx: _Ctx) -> None:
    import lance
    import pyarrow as pa
    from daft import DataType as T
    from daft import col
    frames = _back(ctx, "d_frames").where(col("fail_code").is_null()).select(*FRAME_COLUMNS)
    ctx.stage_rows["e_write"] = _write(ctx, frames, "ad_video_frames")
    # streams：可搬运 catalog，每条流一行，stream_key 相对本输出目录（不复制字节，也不写机器路径）
    meta = (_back(ctx, "d_frames").with_column("_fail", col("fail_code").not_null().cast(T.int64()))
            .groupby("stream_id")
            .agg(col("codec_config_sha").any_value(ignore_nulls=True), col("width").max(), col("height").max(),
                 col("_fail").sum().alias("n_fail"))
            .to_pydict())
    by_id = {sid: (cfg, w, h, "rejected" if nf else "ok") for sid, cfg, w, h, nf in zip(
        meta["stream_id"], meta["codec_config_sha"], meta["width"], meta["height"], meta["n_fail"])}
    s = _back(ctx, "c_streams").to_pydict()
    rows = sorted(zip(s["stream_id"], s["clip_id"], s["camera_id"], s["stream_key"], s["stream_sha256"],
                      s["stream_bytes"], s["n_frames"], s["n_gops"]))
    bad_keys = [r[3] for r in rows if r[3] != stream_key_for(r[1], r[2])]
    if bad_keys:   # Daft 拼出的 key 与纯 Python 规则不一致 = 拼接规则被改，拒绝写 catalog
        raise AssertionError(f"stream_key 与 stream_key_for(clip_id, camera_id) 不一致：{bad_keys[:3]}")
    tbl = pa.table({
        "stream_id": [r[0] for r in rows], "clip_id": [r[1] for r in rows], "camera_id": [r[2] for r in rows],
        "stream_key": [r[3] for r in rows], "stream_sha256": [r[4] for r in rows],
        "stream_bytes": pa.array([r[5] for r in rows], pa.int64()),
        "n_frames": pa.array([r[6] for r in rows], pa.int64()), "n_gops": pa.array([r[7] for r in rows], pa.int64()),
        "codec": ["hevc"] * len(rows), "codec_config_sha": [by_id[r[0]][0] for r in rows],
        "width": pa.array([by_id[r[0]][1] for r in rows], pa.int64()),
        "height": pa.array([by_id[r[0]][2] for r in rows], pa.int64()),
        "status": [by_id[r[0]][3] for r in rows],
    }, schema=pa.schema([pa.field("stream_id", pa.string()), pa.field("clip_id", pa.string()),
                         pa.field("camera_id", pa.string()),
                         pa.field("stream_key", pa.string()), pa.field("stream_sha256", pa.string()),
                         pa.field("stream_bytes", pa.int64()), pa.field("n_frames", pa.int64()),
                         pa.field("n_gops", pa.int64()), pa.field("codec", pa.string()),
                         pa.field("codec_config_sha", pa.string()), pa.field("width", pa.int64()),
                         pa.field("height", pa.int64()), pa.field("status", pa.string())]))
    p = Path(_uri(ctx, "ad_video_streams"))
    if p.exists():
        shutil.rmtree(p)
    lance.write_dataset(tbl, str(p), mode="create", data_storage_version="2.2")
    ctx.counts["ad_video_streams"] = tbl.num_rows


# ============================================================================ 入湖门禁（计时窗口外）
def stream_files_check(streams_uri: str | Path, stream_root: str | Path | None = None) -> dict[str, Any]:
    """逐个外部 stream.bin（stream_root/stream_key）从磁盘重算字节数和 sha256，并与 streams 表记录值对账。

    rollup 用的是**文件实算值**，不是表里存的 sha：stream.bin 被原地改写（字节数不变）时，
    只哈希表内 sha 的 rollup 不会变，冻结就形同虚设。rollup 行只有 stream_id / 字节数 / sha，
    不含机器路径，整个输入目录换机器、换路径后仍相同。缺文件记为 bytes=-1 / sha=missing。
    """
    import lance
    root = Path(stream_root) if stream_root is not None else default_stream_root(streams_uri)
    ds = lance.dataset(str(streams_uri))
    if "stream_key" not in ds.schema.names:
        raise ValueError(f"{streams_uri} 没有 stream_key 列（旧版入湖产物只存机器绝对路径 stream_uri，不可移植），"
                         "请用当前代码重跑入湖")
    rows = ds.to_table(
        columns=["stream_id", "stream_key", "stream_bytes", "stream_sha256"]).to_pylist()
    lines, mismatches = [], []
    paths = [stream_file(root, r["stream_key"]) for r in rows]
    present = [p for p in paths if p.is_file()]
    shas = dict(zip(present, sha256_files(present)))
    for r, p in zip(rows, paths):
        if p in shas:
            n, sha = p.stat().st_size, shas[p]
        else:
            n, sha = -1, "missing"
        if n != int(r["stream_bytes"]) or sha != r["stream_sha256"]:
            mismatches.append({"stream_id": r["stream_id"], "path": str(p), "table_bytes": int(r["stream_bytes"]),
                               "file_bytes": n, "table_sha256": r["stream_sha256"], "file_sha256": sha})
        lines.append(f"{r['stream_id']}\t{n}\t{sha}")
    return {"rollup": hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest(),
            "n_streams": len(rows), "mismatches": mismatches, "stream_root": str(root)}


def stream_rollup_of(out_dir: Path) -> str:
    """dataloader 冻结输入指纹：每条流 (stream_id, 文件字节数, 文件 sha256) 的 rollup，按磁盘上的 stream.bin 实算。"""
    return stream_files_check(Path(out_dir) / "ad_video_streams.lance")["rollup"]


def lance_table_rollup(uri: str | Path, *, exclude: tuple[str, ...] = ("stream",)) -> str:
    """表内容的稳定指纹。

    Lance version 只描述某个目录中的版本号，不能证明另一个目录里同版本号的
    数据相同。dataloader 的冻结输入因此同时记录逻辑行内容 hash；stream.bin 本体由
    ``stream_rollup_of`` 的逐文件 sha 覆盖。
    """
    import lance

    ds = lance.dataset(str(uri))
    cols = [name for name in ds.schema.names if name not in exclude]
    rows = ds.to_table(columns=cols).to_pylist()
    encoded = sorted(
        json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=str)
        for row in rows
    )
    return hashlib.sha256("\n".join(encoded).encode()).hexdigest()


def ingest_gates(out_dir: Path, bag_manifest: dict[str, Any], expected_keyframes: int,
                 gop_size: int) -> dict[str, Any]:
    """从产物独立复算：守恒、码流逐字节、offset 连续、GOP 结构、派生时间戳、关键帧数、必需列。"""
    import lance
    fr = lance.dataset(str(out_dir / "ad_video_frames.lance")).to_table().to_pylist()
    st = lance.dataset(str(out_dir / "ad_video_streams.lance")).to_table(
        columns=list(STREAM_COLUMNS)).to_pylist()
    fl = lance.dataset(str(out_dir / "ad_video_failures.lance")).to_table().to_pylist()
    gates: dict[str, dict[str, Any]] = {}

    n_msgs = sum(sum(b["topics"].values()) for b in bag_manifest["bags"])
    gates["conservation"] = {"ok": n_msgs == len(fr) + len(fl), "bag_messages": n_msgs,
                             "frames": len(fr), "failures": len(fl)}

    raw = {f"{s['scene_token']}/{s['channel']}": s for s in bag_manifest["streams"]}
    bad_bytes = []
    for s in st:
        r = raw.get(s["stream_id"])
        local = stream_file(out_dir, s["stream_key"])
        on_disk = sha256_file(local) if local.is_file() else None
        if r is None or s["stream_sha256"] != r["sha256"] or on_disk != s["stream_sha256"] \
                or s["stream_bytes"] != r["bytes"]:
            bad_bytes.append(s["stream_id"])
    gates["stream_bytes_match_encoder"] = {"ok": not bad_bytes and len(st) == len(raw),
                                           "n_streams": len(st), "n_expected": len(raw), "bad": bad_bytes[:10]}

    by_stream: dict[str, list[dict]] = {}
    for r in fr:
        by_stream.setdefault(r["stream_id"], []).append(r)
    s_bytes = {s["stream_id"]: s["stream_bytes"] for s in st}
    s_cfg = {s["stream_id"]: s["codec_config_sha"] for s in st}
    s_path = {s["stream_id"]: stream_file(out_dir, s["stream_key"]) for s in st}
    off_bad, gop_bad, ts_bad, cfg_bad = [], [], [], []
    for sid, rows in by_stream.items():
        rows.sort(key=lambda r: r["frame_seq_id"])
        off = 0
        for i, r in enumerate(rows):
            if r["frame_seq_id"] != i or r["stream_offset"] != off:
                off_bad.append(sid)
                break
            off += r["stream_size"]
        if off != s_bytes.get(sid):
            off_bad.append(sid)
        gops: dict[int, list[dict]] = {}
        for r in rows:
            gops.setdefault(r["gop_id"], []).append(r)
        last = max(gops)
        for g, grs in gops.items():
            ok = (grs[0]["is_keyframe"] and not any(x["is_keyframe"] for x in grs[1:])
                  and (len(grs) == gop_size or (g == last and len(grs) <= gop_size))
                  and all(x["frame_offset_from_keyframe"] == k for k, x in enumerate(grs))
                  and grs[0]["gop_start_offset"] == grs[0]["stream_offset"]
                  and grs[-1]["gop_end_offset"] == grs[-1]["stream_offset"] + grs[-1]["stream_size"])
            if not ok:
                gop_bad.append(f"{sid}#{g}")
        pts = [r["derived_pts"] for r in rows]
        if (any(b <= a for a, b in zip(pts, pts[1:])) or any(r["derived_dts"] != r["derived_pts"] for r in rows)
                or any(not (r["clock_domain"] and r["pts_rule"] and r["time_base"]) for r in rows)):
            ts_bad.append(sid)
        # 参数集指纹：每帧非空且等于流级值，流级值等于从码流文件首帧独立复算的 VPS/SPS/PPS sha
        cfgs = {r["codec_config_sha"] for r in rows}
        first = rows[0]
        local = s_path.get(sid)
        recomputed = None
        if local is not None and local.is_file():
            with open(local, "rb") as fh:
                fh.seek(first["stream_offset"])
                recomputed = describe_au(fh.read(first["stream_size"]))["codec_config_sha"]
        if None in cfgs or len(cfgs) != 1 or cfgs != {s_cfg.get(sid)} or recomputed not in cfgs:
            cfg_bad.append(sid)
    gates["codec_config"] = {"ok": not cfg_bad, "bad": cfg_bad[:10]}
    # 帧表里的流必须全是 status=ok 且帧数完整；被拒收的流一帧都不能留在帧表里
    st_status = {s["stream_id"]: (s["status"], s["n_frames"]) for s in st}
    status_bad = [sid for sid, rows in by_stream.items()
                  if st_status.get(sid, (None, None))[0] != "ok" or st_status[sid][1] != len(rows)]
    status_bad += [sid for sid, (stt, _) in st_status.items() if stt == "ok" and sid not in by_stream]
    gates["stream_status_consistent"] = {"ok": not status_bad, "bad": status_bad[:10],
                                         "n_rejected": sum(1 for v in st_status.values() if v[0] != "ok")}
    gates["offsets_contiguous"] = {"ok": not off_bad, "bad": sorted(set(off_bad))[:10]}
    gates["gop_structure"] = {"ok": not gop_bad, "gop_size": gop_size, "bad": gop_bad[:10]}
    gates["derived_timestamps"] = {"ok": not ts_bad, "bad": ts_bad[:10]}

    n_key = sum(1 for r in fr if r["sample_token"] is not None)
    gates["keyframe_count"] = {"ok": n_key == expected_keyframes, "frames_with_sample_token": n_key,
                               "expected": expected_keyframes}
    cols = set(lance.dataset(str(out_dir / "ad_video_frames.lance")).schema.names)
    gates["required_columns"] = {"ok": set(FRAME_COLUMNS) <= cols, "missing": sorted(set(FRAME_COLUMNS) - cols)}
    fcodes: dict[str, int] = {}
    for r in fl:
        fcodes[r["fail_code"]] = fcodes.get(r["fail_code"], 0) + 1
    gates["failure_codes_known"] = {"ok": set(fcodes) <= set(FAIL_CODES), "counts": fcodes}
    return {"all_ok": all(g["ok"] for g in gates.values()), "gates": gates}


# ============================================================================ 入口
def run_ad_video_ingest(tables_dir: str, bag_root: str, out_dir: str, *, tier: str,
                        tiers_config: str | Path = DEFAULT_TIERS_CONFIG, verify_bags_mode: str = "sha",
                        partitions: int | None = None) -> dict[str, Any]:
    import daft
    from runner.ad_hardcase import _Meter, resolve_scene_tokens
    tdir = Path(tables_dir)
    tmanifest = json.loads((tdir / "_manifest.json").read_text(encoding="utf-8"))
    bag_dir = Path(bag_root) / tier
    # 视频处理设置档由构建段写进 bag 清单（缺省 = rgb24 既有主线）；冻结 rollup、GOP 规则与下游输出格式都按它取
    mpath = bag_dir / "bag_manifest.json"
    profile = (json.loads(mpath.read_text(encoding="utf-8")).get("video_profile", "rgb24")
               if mpath.is_file() else "rgb24")
    tier_spec = load_video_tier(tiers_config, tier, tmanifest.get("version"), profile=profile)
    scene_tokens = resolve_scene_tokens(tdir, tier_spec["names"])
    bags = verify_bags(bag_dir, tier_spec, verify_bags_mode)
    # clip_id / camera_id 直接拼成 stream_key 目录与文件名：在清空输出目录、写任何 stream.bin 之前拒绝不合规 ID
    for b in bags["manifest"]["bags"]:
        for cam in tier_spec["cameras"]:
            stream_key_for(b["scene_token"], cam)
    meter = _Meter()
    ctx = _Ctx(tables_dir=tdir, bag_dir=bag_dir, out_dir=Path(out_dir), tier=tier_spec, scene_tokens=scene_tokens,
               bags=bags["manifest"]["bags"], meter=meter, partitions=partitions,
               is_ray=daft.get_or_create_runner().name == "ray")
    if ctx.out_dir.exists():
        shutil.rmtree(ctx.out_dir)
    ctx.out_dir.mkdir(parents=True)
    udfs = _make_udfs(tier_spec["cameras"])
    import rosbags.highlevel  # noqa: F401 — 导入成本不进计时窗口

    # A–E 各段的实现取自注册表（runner/op_ledger.py 开放记录，上层工作流按任务声明核对）
    from runner.op_ledger import OperatorDeclarationError, OperatorLedger
    ledger = OperatorLedger(None, runner="ad_video_rosbag_ingest")
    a_read = ledger.resolve("rosbag_manifest_read", "ad_stage")
    b_extract = ledger.resolve("rosbag_topic_extract", "ad_stage")
    c_parts = [ledger.resolve(n, "ad_stage")
               for n in ("h265_nal_parse", "h265_frame_offset_compute", "h265_stream_assemble")]
    if any(f is not c_parts[0] for f in c_parts):
        raise OperatorDeclarationError("C 段 NAL 切分 / offset / 拼流由同一实现完成，三个算子须绑定同一实现")
    d_quality = ledger.resolve("video_frame_quality_join", "ad_stage")
    e_write = ledger.resolve("write_lance", "ad_ingest_tables")

    meter.start()
    t0 = time.perf_counter()
    holder: dict[str, Any] = {}
    stages = [("a_read", lambda: holder.__setitem__("bags", a_read(ctx))),
              ("b_extract", lambda: b_extract(ctx, holder["bags"], udfs)),
              ("c_index", lambda: c_parts[0](ctx, udfs)),
              ("d_quality", lambda: d_quality(ctx)),
              ("e_write", lambda: e_write(ctx))]
    for name, fn in stages:
        with _Stage(ctx, name):
            fn()
    total_s = round(time.perf_counter() - t0, 3)
    peak = meter.peak_mb()
    meter.stop()

    import lance
    n_samples = (lance.dataset(str(tdir / "sample.lance")).to_table(columns=["scene_token"])
                 .column("scene_token").to_pylist())
    n_scope_samples = sum(1 for s in n_samples if s in set(scene_tokens))
    gop_size = int(tier_spec["encoder"]["gop_size"])
    gates = ingest_gates(ctx.out_dir, bags["manifest"], n_scope_samples * len(tier_spec["cameras"]), gop_size)
    stream_rollup = stream_rollup_of(ctx.out_dir)
    frames_ds = lance.dataset(str(ctx.out_dir / "ad_video_frames.lance"))
    formal = bags["formal"] and gates["all_ok"] and ctx.counts.get("ad_video_failures", 0) == 0
    uris = {t: _uri(ctx, t) for t in OUTPUT_TABLES}
    run_result = {
        "status": "ok",
        "formal": formal,
        "exec_runner": "ray" if ctx.is_ray else "local",   # 实际 Daft 执行器（只记元数据，不改计算）
        "scope": {"frozen": bool(bags["frozen_rollup_sha256"]), "freeze_state": bags["freeze_state"], "tier": tier,
                  "scene_names_sha256": tier_spec["names_sha256"], "n_scenes": len(scene_tokens),
                  **({"video_profile": profile} if profile != "rgb24" else {})},
        "fingerprints": {"input_fingerprint": hashlib.sha256(
                             f"{tmanifest.get('fingerprint')}|{tier_spec['names_sha256']}|{bags['rollup_sha256']}"
                             .encode()).hexdigest(),
                         "bag_rollup_sha256": bags["rollup_sha256"],
                         "metadata_fingerprint": tmanifest.get("fingerprint"),
                         "stream_rollup_sha256": stream_rollup},
        "fingerprints_consistent": {"bag_rollup_sha256": bags["verified"]},
        "bag_verify": {"mode": bags["mode"], "verified": bags["verified"],
                       "frozen_rollup_sha256": bags["frozen_rollup_sha256"], "freeze_state": bags["freeze_state"]},
        "bag_manifest": str((bag_dir / "bag_manifest.json").resolve()),
        "gop_size": gop_size,
        "stages_run": [n for n, _ in stages],
        # dataloader 任务的冻结输入：Lance 版本 + 表内容 + 每个外部 stream.bin（stream_rollup 覆盖 sha 与字节数）
        "frozen_output": {"frames_uri": uris["ad_video_frames"], "frames_version": frames_ds.version,
                          "frames_rollup_sha256": lance_table_rollup(uris["ad_video_frames"]),
                          "streams_uri": uris["ad_video_streams"],
                          "streams_version": lance.dataset(uris["ad_video_streams"]).version,
                          "streams_rollup_sha256": lance_table_rollup(uris["ad_video_streams"]),
                          "stream_rollup_sha256": stream_rollup,
                          # 生产机上的 stream_key 根，仅作记录；冻结判定不含任何机器路径
                          "stream_root": str(ctx.out_dir.resolve()),
                          # 取帧各路线、oracle 与张量组装的输出像素格式（rgb24 档不写，缺省即 rgb24）
                          **({"output_pixel_format": tier_spec["output_pixel_format"]}
                             if profile != "rgb24" else {})},
        "gates": gates,
        "lance_outputs": uris,
        "lance_output_versions": {t: lance.dataset(u).version for t, u in uris.items()},
        "primary_output": "ad_video_frames",
    }
    summary = {"n_bags": len(ctx.bags), "n_packets": ctx.counts.get("b_packets"),
               "n_frames": ctx.counts.get("ad_video_frames"), "n_failures": ctx.counts.get("ad_video_failures"),
               "n_streams": ctx.counts.get("ad_video_streams"), "n_scope_samples": n_scope_samples,
               "bag_mb": round(sum(b["bytes"] for b in ctx.bags) / 2 ** 20, 2)}
    b = ctx.stage_metrics.get("b_extract") or {}
    if b.get("wall_s"):
        b["bag_mb_per_s"] = round(summary["bag_mb"] / b["wall_s"], 2)
    return {"dataset_version": tmanifest.get("version"), "tier": tier, "n_scenes": len(scene_tokens),
            "bag_verify": {k: v for k, v in bags.items() if k != "manifest"},
            "partitions": partitions, "stage_metrics": ctx.stage_metrics,
            "stage_s": {k: v["wall_s"] for k, v in ctx.stage_metrics.items()},
            "total_s": total_s, "peak_rss_mb": peak, "summary": summary, "run_result": run_result,
            "operator_execution": ledger.report()}
