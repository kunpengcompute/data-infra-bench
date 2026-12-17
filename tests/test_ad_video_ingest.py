"""AD 视频入湖（pipeline_ad_video_rosbag_ingest，A–E）：Annex-B 解析单测 + 合成小 nuScenes → 真 x265 码流 → 真 ROS1 bag
→ 入湖端到端 + 入湖门禁/golden 正负例。

合成数据只用来验机制（1 scene × 2 路相机 × 12 帧，64×48 小图）；真实数据验收在 nuScenes mini/trainval 上跑
scripts/pipelines/run_ad_video_ingest.py。需要 ffmpeg + libx265，缺则跳过。
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from runner.ad_video_common import bag_rollup, describe_au, split_access_units, split_nals

CAMS = ["CAM_FRONT", "CAM_BACK"]
N_FRAMES = 12          # 每路相机帧数；每 6 帧一个关键帧 sample → 2 个 sample
KEY_EVERY = 6
GOP_PARAMS = "keyint=5:min-keyint=5:scenecut=0:open-gop=0:bframes=0:repeat-headers=1:info=0"


def _have_x265() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return "libx265" in out


pytestmark = pytest.mark.skipif(not _have_x265(), reason="需要 ffmpeg + libx265")


def _jpeg(i: int, cam: int) -> bytes:
    from PIL import Image
    img = Image.new("RGB", (64, 48), ((i * 20) % 256, (cam * 90 + i * 7) % 256, 128))
    for x in range(i * 4 % 64, min(64, i * 4 % 64 + 8)):     # 每帧挪动的竖条，帧间有真实运动
        for y in range(48):
            img.putpixel((x, y), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _write_nusc(root: Path, drop_sd: str | None = None) -> None:
    """1 scene、2 路相机、每路 12 帧（12 Hz）；每 6 帧的首帧是关键帧（对应一个 sample）。"""
    meta = root / "v1.0-test"
    meta.mkdir(parents=True)
    T = {k: [] for k in ("scene", "log", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor",
                         "sample_annotation", "instance", "category", "attribute", "visibility")}
    T["log"].append({"token": "log0", "logfile": "f", "vehicle": "v", "date_captured": "d", "location": "boston"})
    T["scene"].append({"token": "sc0", "log_token": "log0", "nbr_samples": 2, "first_sample_token": "s0",
                       "last_sample_token": "s1", "name": "scene-0001", "description": ""})
    n_samples = N_FRAMES // KEY_EVERY
    for k in range(n_samples):
        T["sample"].append({"token": f"s{k}", "timestamp": 1_000_000 + k * 500_000,
                            "prev": f"s{k - 1}" if k else "", "next": f"s{k + 1}" if k + 1 < n_samples else "",
                            "scene_token": "sc0"})
    for ci, ch in enumerate(CAMS):
        T["sensor"].append({"token": f"sen_{ch}", "channel": ch, "modality": "camera"})
        T["calibrated_sensor"].append({"token": f"cs_{ch}", "sensor_token": f"sen_{ch}", "translation": [0, 0, 0],
                                       "rotation": [1, 0, 0, 0], "camera_intrinsic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
        for i in range(N_FRAMES):
            k = i // KEY_EVERY
            sd = f"sd_{ch}_{i}"
            fn = f"{'samples' if i % KEY_EVERY == 0 else 'sweeps'}/{ch}/f{i:03d}.jpg"
            (root / fn).parent.mkdir(parents=True, exist_ok=True)
            (root / fn).write_bytes(_jpeg(i, ci))
            if sd == drop_sd:
                continue
            ts = 1_000_000 + k * 500_000 + (i % KEY_EVERY) * 83_333 + ci * 7
            T["sample_data"].append({"token": sd, "sample_token": f"s{k}", "ego_pose_token": f"ep_{sd}",
                                     "calibrated_sensor_token": f"cs_{ch}", "timestamp": ts,
                                     "fileformat": "jpg", "is_key_frame": i % KEY_EVERY == 0, "height": 48,
                                     "width": 64, "filename": fn, "prev": "", "next": ""})
            T["ego_pose"].append({"token": f"ep_{sd}", "timestamp": ts, "translation": [0, 0, 0],
                                  "rotation": [1, 0, 0, 0]})
    for name, rows in T.items():
        (meta / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


def _tiers_cfg(path: Path, x265_params: str = GOP_PARAMS, rollup: str | None = None, first_build: bool = False) -> Path:
    names = ["scene-0001"]
    path.write_text(json.dumps({
        "scene_source": "unused.json", "cameras": CAMS,
        "encoder": {"codec": "libx265", "preset": "ultrafast", "framerate": 12, "pix_fmt": "yuv420p",
                    "x265_params": x265_params, "gop_size": 5, "bitstream": "annex-b"},
        "tiers": {"t1": {"scene_names": names, "names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
                         "bag_rollup_sha256": rollup,
                         **({"freeze_on_first_build": True} if first_build else {})}}}), encoding="utf-8")
    return path


def _tables(base: Path, root: Path, name: str = "tables") -> Path:
    from scripts.data.build_nusc_tables_lance import build_tables, find_meta_dir
    tables = base / name / "v1.0-test"
    build_tables(find_meta_dir(str(root)), tables, None)
    return tables


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """合成 nuScenes + 表 + 真 x265 码流 + 真 ROS1 bag（未冻结）。"""
    from scripts.data.build_nusc_h265_rosbag import build
    base = tmp_path_factory.mktemp("advideo")
    root = base / "nusc"
    _write_nusc(root)
    tables = _tables(base, root)
    cfg = _tiers_cfg(base / "tiers.json")
    man = build(tables, root, "t1", base / "bags", workers=2, tiers_cfg=cfg)
    return {"base": base, "root": root, "tables": tables, "cfg": cfg, "bag_root": base / "bags", "manifest": man}


def _ingest(s, out: str, cfg: Path | None = None, tables: Path | None = None):
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest
    return run_ad_video_ingest(str(tables or s["tables"]), str(s["bag_root"]), str(s["base"] / out), tier="t1",
                               tiers_config=cfg or s["cfg"])


def _contract():
    golden = json.loads(Path("configs/golden_acceptance.json").read_text(encoding="utf-8"))
    return {**golden["defaults"], **golden["pipelines"]["pipeline_ad_video_rosbag_ingest"],
            "pipeline_id": "pipeline_ad_video_rosbag_ingest"}


def _golden(run_result):
    from runner.golden_acceptance import check_golden, validate_contract
    from runner.golden_extract import extract_observed
    c = _contract()
    assert validate_contract(c) == []
    return check_golden(c, extract_observed(run_result, c, root="/"))


# ---------------------------------------------------------------- Annex-B 解析
def test_split_access_units_conserves_bytes_and_gop_layout(synth):
    raw = (synth["bag_root"] / synth["manifest"]["streams"][0]["raw_rel_path"]).read_bytes()
    aus = split_access_units(raw)
    assert len(aus) == N_FRAMES and b"".join(aus) == raw
    desc = [describe_au(a) for a in aus]
    assert [d["is_idr"] for d in desc] == [i % 5 == 0 for i in range(N_FRAMES)]
    assert all(d["has_param_sets"] for d in desc[::5]) and not any(d["has_param_sets"] for d in desc[1:5])
    assert len({d["codec_config_sha"] for d in desc[::5]}) == 1


def test_split_nals_rejects_leading_garbage():
    with pytest.raises(ValueError):
        split_nals(b"\x07\x00\x00\x01\x40\x01")


def test_bag_rollup_is_order_independent():
    a = [{"name": "x.bag", "bytes": 1, "sha256": "a"}, {"name": "y.bag", "bytes": 2, "sha256": "b"}]
    assert bag_rollup(a) == bag_rollup(list(reversed(a)))
    assert bag_rollup(a) != bag_rollup([a[0], {**a[1], "sha256": "c"}])


def test_generator_bag_matches_manifest(synth):
    from rosbags.highlevel import AnyReader
    m = synth["manifest"]
    assert m["n_frames"] == N_FRAMES * len(CAMS) and m["n_key_frames"] == 2 * len(CAMS)
    bag = synth["bag_root"] / m["bags"][0]["rel_path"]
    with AnyReader([bag]) as r:
        topics = {c.topic: c.msgcount for c in r.connections}
        assert {c.msgtype for c in r.connections} == {"foxglove_msgs/msg/CompressedVideo"}
    assert topics == {f"/{c}/h265": N_FRAMES for c in CAMS}


# ---------------------------------------------------------------- 入湖端到端
@pytest.fixture(scope="module")
def diag_run(synth):
    return _ingest(synth, "out_diag")


def test_e2e_ingest_gates_and_frames(diag_run, synth):
    import lance
    rr = diag_run["run_result"]
    assert rr["gates"]["all_ok"], rr["gates"]
    assert rr["formal"] is False and rr["scope"]["frozen"] is False     # 未冻结 → 只能诊断
    fr = lance.dataset(rr["lance_outputs"]["ad_video_frames"]).to_table().to_pylist()
    assert len(fr) == N_FRAMES * len(CAMS)
    f0 = sorted((r for r in fr if r["camera_id"] == "CAM_FRONT"), key=lambda r: r["frame_seq_id"])
    assert [r["gop_id"] for r in f0] == [i // 5 for i in range(N_FRAMES)]
    assert [r["frame_offset_from_keyframe"] for r in f0] == [i % 5 for i in range(N_FRAMES)]
    assert [r["sample_token"] for r in f0] == [f"s{i // KEY_EVERY}" if i % KEY_EVERY == 0 else None
                                              for i in range(N_FRAMES)]
    assert all(r["clock_domain"] == "msg_stamp" and r["derived_dts"] == r["derived_pts"] for r in f0)
    assert f0[0]["derived_pts"] == 0 and f0[1]["derived_pts"] == 83_333


def test_golden_rejects_unfrozen_bags(diag_run):
    errs = _golden(diag_run["run_result"])
    assert len(errs) == 1 and "未冻结" in errs[0], errs


@pytest.fixture(scope="module")
def formal_run(synth):
    cfg = _tiers_cfg(synth["base"] / "tiers_frozen.json", rollup=synth["manifest"]["bag_rollup_sha256"])
    return _ingest(synth, "out_formal", cfg=cfg)


def test_golden_formal_passes(formal_run):
    assert formal_run["run_result"]["formal"] is True
    assert _golden(formal_run["run_result"]) == []


def test_golden_catches_tampered_stream_file(formal_run):
    """外部 blob 指向的 stream.bin 被改一个字节：表里的 sha 没变，但 golden 从文件重算即报出。"""
    import lance
    from runner.ad_video_common import default_stream_root, stream_file
    rr = formal_run["run_result"]
    uri = rr["lance_outputs"]["ad_video_streams"]
    st = lance.dataset(uri).to_table(columns=["stream_key"]).to_pylist()
    victim = stream_file(default_stream_root(uri), st[0]["stream_key"])
    saved = victim.read_bytes()
    try:
        victim.write_bytes(saved[:100] + bytes([saved[100] ^ 0xFF]) + saved[101:])
        errs = _golden(rr)
        assert any("stream_bytes_match_encoder" in e for e in errs), errs
    finally:
        victim.write_bytes(saved)


def test_unfrozen_tier_marked_first_build_establishes_the_freeze(synth):
    """尚无冻结值、配置允许首次确立：本次 bag rollup 即冻结值，formal 照常判定，并标 first_build。"""
    from runner import ad_video_chain
    cfg = _tiers_cfg(synth["base"] / "tiers_first.json", first_build=True)
    rr = _ingest(synth, "out_first", cfg=cfg)["run_result"]
    assert rr["formal"] is True and rr["scope"]["freeze_state"] == "first_build"
    assert rr["bag_verify"]["frozen_rollup_sha256"] is None and rr["fingerprints"]["bag_rollup_sha256"]
    plain = _ingest(synth, "out_plain", cfg=_tiers_cfg(synth["base"] / "tiers_plain.json"))["run_result"]
    assert plain["formal"] is False and plain["scope"]["freeze_state"] == "unfrozen"
    # 复用核对：只认配置允许且结果自己标 first_build 的；写回冻结值后按值核对
    import json as _json
    tiers = synth["base"] / "tiers_check.json"
    for slot, ingest, want in ((
            {"bag_rollup_sha256": None, "freeze_on_first_build": True}, rr, True),
            ({"bag_rollup_sha256": None, "freeze_on_first_build": True}, plain, False),
            ({"bag_rollup_sha256": None}, rr, False),
            ({"bag_rollup_sha256": rr["fingerprints"]["bag_rollup_sha256"]}, rr, True),
            ({"bag_rollup_sha256": "0" * 64}, rr, False)):
        tiers.write_text(_json.dumps({"tiers": {"t1": slot}}), encoding="utf-8")
        old_cfg = ad_video_chain.DEFAULT_TIERS_CONFIG
        ad_video_chain.DEFAULT_TIERS_CONFIG = tiers
        try:
            assert ad_video_chain.bag_freeze_matches(rr if ingest is rr else plain) is want, slot
        finally:
            ad_video_chain.DEFAULT_TIERS_CONFIG = old_cfg


def test_frozen_rollup_mismatch_refuses_to_run(synth):
    cfg = _tiers_cfg(synth["base"] / "tiers_wrong.json", rollup="0" * 64)
    with pytest.raises(ValueError, match="输入被换"):
        _ingest(synth, "out_wrong", cfg=cfg)


def test_unmatched_metadata_rejects_whole_stream(synth):
    """一帧在元数据里找不到：该帧记 unmatched_sample_data，同流其余帧记 stream_rejected；帧表只留完整的流。"""
    import lance
    root2 = synth["base"] / "nusc_drop"
    _write_nusc(root2, drop_sd="sd_CAM_BACK_7")
    tables2 = _tables(synth["base"], root2, "tables_drop")
    m = _ingest(synth, "out_drop", tables=tables2)
    rr = m["run_result"]
    fl = lance.dataset(rr["lance_outputs"]["ad_video_failures"]).to_table().to_pylist()
    assert {(f["fail_code"], f["failure_scope"]) for f in fl if f["frame_seq_id"] == 7} == {
        ("unmatched_sample_data", "frame")}
    assert sorted(f["frame_seq_id"] for f in fl if f["fail_code"] == "stream_rejected") == [
        i for i in range(N_FRAMES) if i != 7]
    assert {f["camera_id"] for f in fl} == {"CAM_BACK"}
    st = {r["camera_id"]: r["status"] for r in lance.dataset(rr["lance_outputs"]["ad_video_streams"])
          .to_table(columns=["camera_id", "status"]).to_pylist()}
    assert st == {"CAM_FRONT": "ok", "CAM_BACK": "rejected"}
    g = rr["gates"]["gates"]
    assert g["conservation"]["ok"] and g["conservation"]["failures"] == N_FRAMES
    assert g["offsets_contiguous"]["ok"] and g["gop_structure"]["ok"] and g["stream_status_consistent"]["ok"]
    assert not g["keyframe_count"]["ok"]                     # 拒收一条流 = 少了这路相机的关键帧，必须报出
    errs = _golden(rr)
    assert any("失败帧" in e for e in errs) and any("keyframe_count" in e for e in errs), errs
    assert not any("非法枚举" in e or "缺列" in e for e in errs), errs


def test_open_gop_stream_is_rejected(tmp_path):
    """开放 GOP（CRA）码流：生成脚本拒绝；直接写进 bag 时入湖把整条流路由到失败表，守恒仍成立。"""
    from scripts.data.build_nusc_h265_rosbag import _check_gops, _encode, write_bag
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest
    root = tmp_path / "nusc"
    _write_nusc(root)
    tables = _tables(tmp_path, root)
    params = "keyint=5:min-keyint=5:scenecut=0:open-gop=1:bframes=0:repeat-headers=1:info=0"
    cfg = _tiers_cfg(tmp_path / "tiers.json", x265_params=params)
    enc = json.loads(cfg.read_text())["encoder"]
    import lance
    sd = lance.dataset(str(tables / "sample_data.lance")).to_table().to_pylist()
    streams, meta = {}, []
    for ch in CAMS:
        rows = sorted((r for r in sd if r["calibrated_sensor_token"] == f"cs_{ch}"), key=lambda r: r["timestamp"])
        e = _encode({"encoder": enc, "files": [str(root / r["filename"]) for r in rows],
                     "out": str(tmp_path / "bags/t1/streams/scene-0001" / f"{ch}.hevc")})
        aus = split_access_units(Path(e["out"]).read_bytes())
        with pytest.raises(AssertionError):
            _check_gops(aus, 5, ch)
        streams[ch] = (rows, aus)
        meta.append({"scene_token": "sc0", "channel": ch, "sha256": e["sha256"], "bytes": e["bytes"],
                     "n_key_frames": 2, "raw_rel_path": str(Path(e["out"]).relative_to(tmp_path / "bags"))})
    bag = tmp_path / "bags/t1/bags/scene-0001.bag"
    counts = write_bag(bag, streams)
    bags = [{"name": bag.name, "scene_name": "scene-0001", "scene_token": "sc0", "rel_path": "t1/bags/scene-0001.bag",
             "bytes": bag.stat().st_size, "sha256": hashlib.sha256(bag.read_bytes()).hexdigest(), "topics": counts}]
    names_sha = json.loads(cfg.read_text())["tiers"]["t1"]["names_sha256"]
    (tmp_path / "bags/t1/bag_manifest.json").write_text(json.dumps(
        {"names_sha256": names_sha, "bags": bags, "streams": meta, "bag_rollup_sha256": bag_rollup(bags)}))
    m = run_ad_video_ingest(str(tables), str(tmp_path / "bags"), str(tmp_path / "out"), tier="t1", tiers_config=cfg)
    g = m["run_result"]["gates"]["gates"]
    assert g["conservation"]["ok"] and g["conservation"]["frames"] == 0
    counts = g["failure_codes_known"]["counts"]
    assert counts.get("open_gop") and set(counts) <= {"open_gop", "stream_rejected"}, counts
    assert not m["run_result"]["gates"]["all_ok"]


# ---------------------------------------------------------------- GOP dataloader（F–I）
def _m2_ingest_result(formal_run):
    """入湖真实冻结输出，加上取帧阶段需要的表内容指纹。"""
    from runner.ad_video_gop_dataloader import freeze_input
    rr = dict(formal_run["run_result"])
    fo = dict(rr["frozen_output"])
    fo.update(freeze_input(fo["frames_uri"], fo["streams_uri"]))
    rr["frozen_output"] = fo
    return rr


def _m2_contract():
    golden = json.loads(Path("configs/golden_acceptance.json").read_text(encoding="utf-8"))
    return {**golden["defaults"], **golden["pipelines"]["pipeline_ad_video_gop_dataloader"],
            "pipeline_id": "pipeline_ad_video_gop_dataloader"}


def test_dataloader_rejects_pre_table_rollup_ingest_result(formal_run):
    """旧入湖 result 只有 Lance version 时不能伪装成冻结输入。"""
    from runner.ad_video_gop_dataloader import VideoInputFreezeError, verify_frozen_input
    frozen = formal_run["run_result"]["frozen_output"]
    old = {key: frozen[key] for key in ("frames_version", "streams_version", "stream_rollup_sha256")}
    with pytest.raises(VideoInputFreezeError, match="缺冻结字段"):
        verify_frozen_input(frozen["frames_uri"], frozen["streams_uri"], old)


def _run_m2(formal_run, out, **kw):
    from runner.ad_video_gop_dataloader import run_ad_video_gop_dataloader
    rr = _m2_ingest_result(formal_run)
    kw.setdefault("shape", "r2s")
    kw.setdefault("batch_limit", 1)
    return run_ad_video_gop_dataloader(rr["frozen_output"]["frames_uri"], rr["frozen_output"]["streams_uri"], out,
                                       ingest_result=rr, **kw)


def _m2_golden(run_result):
    from runner.golden_acceptance import check_golden, validate_contract
    from runner.golden_extract import extract_observed
    c = _m2_contract()
    assert validate_contract(c) == []
    return check_golden(c, extract_observed(run_result, c, root="/"))


@pytest.fixture(scope="module")
def m2_run(formal_run, tmp_path_factory):
    out = tmp_path_factory.mktemp("m2") / "dataloader"
    return {"out": out, "m": _run_m2(formal_run, out, paths=("b1", "b2"), rounds=2)}


def test_dataloader_b1_b2_and_independent_oracle(m2_run):
    """B1/B2 在 Daft UDF 上执行，逐目标与独立顺序解码一致，结果保留请求顺序，golden 通过。"""
    m, out = m2_run["m"], m2_run["out"]
    assert m["requests"] == 6 and m["unique_gops"] == 4 and m["read_ranges"] == 2
    pm = m["path_metrics"]
    assert pm["b1"]["read_calls"] == 6
    assert pm["b2"]["read_calls"] == 2 and pm["b2"]["decoded_gops"] == 4 and pm["b2"]["groups"] == 2
    import lance
    got = lance.dataset(str(out / "ad_video_target_results.lance")).to_table().to_pylist()
    assert [r["slot"] for r in got if r["path"] == "b1"] == list(range(6))
    assert all(r["status"] == "ok" and r["psnr_db"] == float("inf") for r in got)
    rr = m["run_result"]
    assert rr["gates"]["all_ok"], rr["gates"]
    assert rr["rounds_consistent"] and len(pm["b1"]["rounds_wall_s"]) == 2
    assert rr["exec_config"]["daft_runner"] == "native" and rr["formal_perf"] is False
    assert rr["gates"]["gates"]["execution_placement"] is True
    assert pm["b1"]["udf_worker_pids"] == [rr["exec_config"]["driver_pid"]]
    assert _m2_golden(rr) == []


def test_dataloader_i_stage_is_driver_python_and_timed_separately(m2_run):
    """I 在 driver 上用 Python/NumPy 组装：来源登记为 driver_python，窗口内单列组装耗时。"""
    from runner import op_source_policy as osp
    task = json.loads(Path("tasks/pipeline_ad_video_gop_dataloader.json").read_text(encoding="utf-8"))
    i_stage = next(s for s in task["pipeline"] if s["dj_ops"] == "ad_video_tensor_assemble")
    assert i_stage["impl"] == "driver_python" == osp.daft_impl("ad_video_tensor_assemble")
    for path in ("b1", "b2"):
        pm = m2_run["m"]["path_metrics"][path]
        assert pm["daft_fgh_s_total"] > 0 and pm["i_assemble_s_total"] > 0
        for w in pm["windows"]:
            assert w["daft_fgh_s"] + w["i_assemble_s"] <= w["wall_s"] + 1e-6
    # 计时口径写死在运行事实里：每个查询窗口冷启动 UDF，不得被当成常驻 worker 吞吐
    assert m2_run["m"]["run_result"]["exec_config"]["udf_lifecycle"] == "per_query_window_cold"
    assert task["timing"]["udf_lifecycle"].startswith("per_query_window_cold")


def test_b2_decodes_only_up_to_last_target_in_gop(m2_run):
    """B2 读整个 GOP，但只解到组内最后一个目标帧：解码帧数 = oracle 独立重算的最小值，少于整组全解。"""
    rr = m2_run["m"]["run_result"]
    pm, g = m2_run["m"]["path_metrics"]["b2"], rr["gates"]
    assert g["gates"]["b2_decode_minimal"] is True
    assert pm["decoded_frames"] == g["details"]["expected_b2_decoded_frames"]
    assert pm["decoded_frames"] < pm["decoded_gops"] * 5      # 合成流 GOP=5：整组全解会更多


def test_seq_path_decodes_from_stream_start_and_matches_oracle(formal_run, tmp_path):
    """SEQ（无帧索引）对照：结果与 oracle 逐目标一致，解码帧数 = 从流起点到组内最后目标，不少于 B2。"""
    m = _run_m2(formal_run, tmp_path / "seq", paths=("b2", "seq"))
    rr, pm = m["run_result"], m["path_metrics"]
    assert rr["gates"]["all_ok"], rr["gates"]
    assert rr["gates"]["gates"]["seq_decode_from_start"] is True
    assert pm["seq"]["decoded_frames"] == rr["gates"]["details"]["expected_seq_decoded_frames"]
    assert pm["seq"]["decoded_frames"] >= pm["b2"]["decoded_frames"]   # 合成流太短，真实差距看 mini s10
    assert _m2_golden(rr) == []


def test_dataloader_tensor_layout(m2_run):
    """I：标准形状交付 [history, camera, H, W, 3] uint8 RGB24，相机按 CAMERAS 固定顺序。"""
    spec = m2_run["m"]["run_result"]["tensor_spec"]
    assert spec["example_batch_shape"] == [3, 2, 48, 64, 3]
    assert spec["dtype"] == "uint8" and spec["color"] == "RGB24" and spec["c_contiguous"]
    assert spec["cameras"] == ["CAM_FRONT", "CAM_BACK"] and spec["history"] == [0, 1, 2]
    req = [json.loads(x) for x in (m2_run["out"] / "ad_video_requests.jsonl").read_text().splitlines()]
    assert [(r["history_index"], r["camera_id"]) for r in req] == [
        (h, c) for h in range(3) for c in ("CAM_FRONT", "CAM_BACK")]


def test_golden_rejects_all_targets_failed(m2_run, tmp_path):
    """所有目标都报 decode_error 的结果表不能通过 golden。"""
    import lance
    import pyarrow as pa
    rr = json.loads(json.dumps(m2_run["m"]["run_result"], default=str))
    src = m2_run["out"]
    out = tmp_path / "dl"
    shutil.copytree(src, out)
    res = lance.dataset(str(out / "ad_video_target_results.lance")).to_table().to_pylist()
    for r in res:
        r.update(status="failed", failure_code="decode_error", rgb_sha256=None, psnr_db=None)
    shutil.rmtree(out / "ad_video_target_results.lance")
    lance.write_dataset(pa.Table.from_pylist(res), str(out / "ad_video_target_results.lance"))
    rr["lance_outputs"] = {k: str(out / Path(v).name) for k, v in rr["lance_outputs"].items()}
    errs = _m2_golden(rr)
    assert any("targets_match_oracle" in e for e in errs) and any("targets_decoded" in e for e in errs), errs


def test_freeze_recomputes_stream_bin_sha(formal_run):
    """stream.bin 原地改写（字节数不变）也必须被冻结复核拒绝：rollup 来自文件实算 sha，不是表里存的 sha。"""
    import lance
    from runner.ad_video_common import default_stream_root, stream_file
    from runner.ad_video_gop_dataloader import VideoInputFreezeError, verify_frozen_input
    rr = _m2_ingest_result(formal_run)
    fo = rr["frozen_output"]
    key = lance.dataset(fo["streams_uri"]).to_table(columns=["stream_key"]).to_pylist()[0]["stream_key"]
    victim = stream_file(default_stream_root(fo["streams_uri"]), key)
    raw = victim.read_bytes()
    try:
        victim.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
        with pytest.raises(VideoInputFreezeError, match="stream.bin"):
            verify_frozen_input(fo["frames_uri"], fo["streams_uri"], fo)
    finally:
        victim.write_bytes(raw)
    verify_frozen_input(fo["frames_uri"], fo["streams_uri"], fo)


def test_stream_key_must_be_relative():
    from runner.ad_video_common import stream_file
    assert stream_file("/r", "streams/c/CAM_FRONT.bin") == Path("/r/streams/c/CAM_FRONT.bin")
    for bad in ("/abs/x.bin", "../x.bin", "streams/../../x.bin", ""):
        with pytest.raises(ValueError):
            stream_file("/r", bad)


def test_key_components_reject_path_like_ids():
    from runner.ad_video_common import check_key_component, stream_file, stream_key_for
    assert stream_key_for("e7ef871f77f44331aefdebc24ec034b7", "CAM_FRONT") == (
        "streams/e7ef871f77f44331aefdebc24ec034b7/CAM_FRONT.bin")
    for bad in ("", ".", "..", "a..b", ".hidden", "a/b", "a\\b", "../x", "clip 01", "片段", "x" * 129, None):
        with pytest.raises(ValueError):
            check_key_component(bad, "clip_id")
    with pytest.raises(ValueError):
        stream_file("/r", "streams/a b/CAM_FRONT.bin")


def test_ingest_rejects_path_like_clip_id_before_writing(synth, tmp_path):
    """AD 自由格式 clip_id 含路径分隔或 ..：在清空输出目录、写任何 stream.bin 之前拒绝。"""
    bag_root = tmp_path / "bags"
    shutil.copytree(synth["bag_root"], bag_root)
    mpath = bag_root / "t1" / "bag_manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    man["bags"][0]["scene_token"] = "../escape"
    mpath.write_text(json.dumps(man), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep").write_text("x", encoding="utf-8")
    from runner.ad_video_rosbag_ingest import run_ad_video_ingest
    with pytest.raises(ValueError, match="stream_key 路径段"):
        run_ad_video_ingest(str(synth["tables"]), str(bag_root), str(out), tier="t1", tiers_config=synth["cfg"])
    assert (out / "keep").is_file() and not (tmp_path / "escape").exists()


def test_frozen_bundle_is_portable(formal_run, m2_run, tmp_path):
    """整个入湖目录拷到另一路径（原 stream.bin 不可见）：冻结指纹与逐目标结果都与原地运行相同。

    Lance 外部 blob 只能存本机绝对 URI，所以冻结 catalog 不写 blob 列；dataloader 必须只靠
    stream_key + 运行时 stream_root 建本机绑定，才能读到字节。原 streams/ 藏起来就能证明没有偷读旧路径。
    """
    import lance
    from runner.ad_video_gop_dataloader import FREEZE_KEYS, run_ad_video_gop_dataloader
    src = Path(formal_run["run_result"]["frozen_output"]["streams_uri"]).parent
    moved = tmp_path / "elsewhere" / "ingest"
    shutil.copytree(src, moved)
    streams = lance.dataset(str(moved / "ad_video_streams.lance")).to_table()
    assert "stream" not in streams.schema.names, "可搬运 catalog 不应带本机 blob 列"
    assert str(src) not in json.dumps(streams.to_pylist()), "streams 表不应含机器路径"
    ref = m2_run["m"]["run_result"]
    req = [json.loads(x) for x in (m2_run["out"] / "ad_video_requests.jsonl").read_text().splitlines()]
    ingest = _m2_ingest_result_from(formal_run, src)     # 原地算出的冻结期望（藏之前）
    hidden = src / "streams.hidden"
    (src / "streams").rename(hidden)
    try:
        m = run_ad_video_gop_dataloader(moved / "ad_video_frames.lance", moved / "ad_video_streams.lance",
                                        tmp_path / "dl", ingest_result=ingest, request_rows=req, paths=("b1", "b2"))
    finally:
        hidden.rename(src / "streams")
    rr = m["run_result"]
    assert rr["gates"]["all_ok"], rr["gates"]
    assert rr["stream_binding"]["stream_root"] == str(moved.resolve())
    assert {k: rr["frozen_input"][k] for k in FREEZE_KEYS} == {k: ref["frozen_input"][k] for k in FREEZE_KEYS}
    assert rr["fingerprints"]["input_fingerprint"] == ref["fingerprints"]["input_fingerprint"]
    key = lambda r: (r["path"], r["batch_id"], r["slot"], r["status"], r["rgb_sha256"])
    got = sorted(map(key, lance.dataset(rr["lance_outputs"]["ad_video_target_results"]).to_table().to_pylist()))
    want = sorted(map(key, lance.dataset(ref["lance_outputs"]["ad_video_target_results"]).to_table().to_pylist()))
    assert got == want


def _m2_ingest_result_from(formal_run, src):
    """原地（生产机路径）算出的冻结输入，作为搬运后运行的期望值。"""
    rr = _m2_ingest_result(formal_run)
    assert Path(rr["frozen_output"]["streams_uri"]).parent == src
    return rr


def test_placement_gate_rejects_ray_falling_back_to_driver():
    """Ray 配置下若 UDF 实际在 driver 进程执行（或 runner 不符），执行位置门禁必须不过。"""
    from runner.ad_video_gop_dataloader import placement_check
    from dataclasses import asdict
    from runner.ad_video_gop_dataloader import ExecConfig
    ray = {**asdict(ExecConfig(runner="ray", udf_concurrency=4)), "daft_runner": "ray", "driver_pid": 100,
           "expected_udf_in_driver": False}
    native = {**asdict(ExecConfig()), "daft_runner": "native", "driver_pid": 100, "expected_udf_in_driver": True}
    pm = lambda *pids: {"b1": {"udf_worker_pids": list(pids)}, "b2": {"udf_worker_pids": list(pids)}}
    assert placement_check(ray, pm(201, 202), ("b1", "b2"))["ok"]
    assert not placement_check(ray, pm(100), ("b1", "b2"))["ok"]
    assert not placement_check(ray, pm(100, 201), ("b1", "b2"))["ok"]
    assert not placement_check({**ray, "daft_runner": "native"}, pm(201), ("b1", "b2"))["ok"]
    assert not placement_check(ray, pm(), ("b1", "b2"))["ok"]
    assert placement_check(native, pm(100), ("b1", "b2"))["ok"]
    assert not placement_check(native, pm(201), ("b1", "b2"))["ok"]
    assert not placement_check(None, pm(100), ("b1", "b2"))["ok"]
    # 自报的期望位置与配置推出的不符（ray 配置却声称应在 driver）也不过
    assert not placement_check({**ray, "expected_udf_in_driver": True}, pm(100), ("b1", "b2"))["ok"]


def test_dataloader_ray_runs_udfs_in_ray_workers(formal_run, m2_run, tmp_path):
    """独立子进程跑 --use-ray（Daft runner 一个进程只能设一次）：runner=ray、UDF pid 全不是 driver、
    与 native 同一请求清单逐目标一致（check_ad_video_oracle 交叉比对）。"""
    import os
    import sys
    pytest.importorskip("ray")
    ingest = tmp_path / "ingest_result.json"
    ingest.write_text(json.dumps(_m2_ingest_result(formal_run), default=str), encoding="utf-8")
    native = tmp_path / "native_result.json"
    native.write_text(json.dumps({"pipeline_ad_video_gop_dataloader": m2_run["m"]["run_result"]}, default=str),
                      encoding="utf-8")
    fo = m2_run["m"]["run_result"]["frozen_input"]
    out, result = tmp_path / "ray", tmp_path / "ray_result.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("VOLC_UDF_")}
    run = subprocess.run([sys.executable, "scripts/pipelines/run_ad_video_gop_dataloader.py",
                          "--frames-uri", fo["frames_uri"], "--streams-uri", fo["streams_uri"],
                          "--ingest-result", str(ingest), "--request-file", str(m2_run["out"] / "ad_video_requests.jsonl"),
                          "--use-ray", "--ray-num-cpus", "2", "--partitions", "2", "--udf-concurrency", "2",
                          "--rounds", "2", "--out-dir", str(out), "--result-json", str(result)],
                         capture_output=True, text=True, env=env, timeout=600)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    rr = json.loads(result.read_text(encoding="utf-8"))["pipeline_ad_video_gop_dataloader"]
    ex = rr["exec_config"]
    assert ex["daft_runner"] == "ray" and ex["expected_udf_in_driver"] is False
    assert rr["gates"]["gates"]["execution_placement"] is True
    for path in ("b1", "b2"):
        pids = rr["path_metrics"][path]["udf_worker_pids"]
        assert pids and ex["driver_pid"] not in pids
    check = subprocess.run([sys.executable, "scripts/validation/check_ad_video_oracle.py", "--result-json", str(result),
                            "--compare-result-json", str(native)], capture_output=True, text=True, env=env, timeout=600)
    assert check.returncode == 0, check.stdout[-3000:] + check.stderr[-3000:]
    cr = json.loads(check.stdout)["cross_run"]
    assert cr["runners"] == ["ray", "native"] and not cr["differences"] and cr["targets_identical"] == 12


def _c_request(stream, batch, slot, seq, camera="CAM_FRONT", history=0):
    return {"batch_id": batch, "slot": slot, "shape": "c", "requested_sample_token": "c",
            "history_index": history, "camera_id": camera, "target_stream_id": stream,
            "target_frame_seq_id": seq}


def test_range_expectation_is_independent_of_g_plan(formal_run, tmp_path, monkeypatch):
    """被测 G 计划若把隔开的 GOP 合成一段，独立期望必须抓到（旧实现用 G 计划自证会放过）。"""
    import lance
    import runner.ad_video_gop_dataloader as dl
    frames_uri = formal_run["run_result"]["frozen_output"]["frames_uri"]
    stream = next(r["stream_id"] for r in lance.dataset(frames_uri).to_table().to_pylist() if r["camera_id"] == "CAM_FRONT")
    real = dl._gop_plan

    def bridging(joined):     # 错误实现：同批同流一律合成一段
        from daft import col
        gops, _ = real(joined)
        ranges = gops.groupby("batch_id", "stream_id").agg(
            col("gop_start_offset").min().alias("read_start"), col("gop_end_offset").max().alias("read_end"),
            col("gop_id").count().alias("n_gops")).with_column("run_id", col("n_gops") * 0 + 1)
        return gops, ranges
    monkeypatch.setattr(dl, "_gop_plan", bridging)
    m = _run_m2(formal_run, tmp_path / "dl", paths=("b2",),
                request_rows=[_c_request(stream, "b0", 0, 0), _c_request(stream, "b0", 1, 10)])
    g = m["run_result"]["gates"]["gates"]
    assert g["range_plan"] is False and g["b2_gop_reuse"] is False
    assert g["targets_match_oracle"] is True       # 读多了照样解得对，但读取计划错误必须暴露
    assert any("range_plan" in e for e in _m2_golden(m["run_result"]))


def test_c_shape_missing_camera_and_duplicates(formal_run, tmp_path):
    """C：缺相机给 missing_camera、重复目标每次都返回同一像素；非矩形批按 [slot, H, W, 3] 交付。"""
    import lance
    frames_uri = formal_run["run_result"]["frozen_output"]["frames_uri"]
    stream = next(r["stream_id"] for r in lance.dataset(frames_uri).to_table().to_pylist() if r["camera_id"] == "CAM_FRONT")
    clip = stream.split("/")[0]
    reqs = [_c_request(stream, "c0", 0, 3), _c_request(stream, "c0", 1, 3),
            _c_request(f"{clip}/CAM_FRONT_LEFT", "c0", 2, 3, camera="CAM_FRONT_LEFT")]
    m = _run_m2(formal_run, tmp_path / "dl", paths=("b1", "b2"), request_rows=reqs)
    rr = m["run_result"]
    assert rr["gates"]["all_ok"], rr["gates"]
    got = lance.dataset(str(tmp_path / "dl" / "ad_video_target_results.lance")).to_table().to_pylist()
    b2 = [r for r in got if r["path"] == "b2"]
    assert [r["status"] for r in b2] == ["ok", "ok", "failed"] and b2[2]["failure_code"] == "missing_camera"
    assert b2[0]["rgb_sha256"] == b2[1]["rgb_sha256"]
    assert rr["tensor_spec"]["example_batch_shape"] == [3, 48, 64, 3]
    assert _m2_golden(rr) == []


def test_gop_coalesce_does_not_bridge_holes_or_batches(formal_run):
    """G 阶段两条负例：跳过 GOP 不合并，batch 边界不合并。"""
    import lance
    from runner.ad_video_gop_dataloader import plan_requests
    frames_uri = formal_run["run_result"]["frozen_output"]["frames_uri"]
    rows = lance.dataset(frames_uri).to_table().to_pylist()
    stream = next(r["stream_id"] for r in rows if r["camera_id"] == "CAM_FRONT")
    targets = {int(r["frame_seq_id"]): r for r in rows if r["stream_id"] == stream and r["frame_offset_from_keyframe"] == 0}
    def req(batch, slot, seq):
        return {"batch_id": batch, "slot": slot, "shape": "c", "requested_sample_token": "c",
                "history_index": 0, "camera_id": "CAM_FRONT", "target_stream_id": stream,
                "target_frame_seq_id": seq}
    _, _, skipped = plan_requests(frames_uri, [req("b0", 0, 0), req("b0", 1, 10)])
    assert [(r["read_start"], r["read_end"], r["n_gops"]) for r in skipped] == [
        (targets[0]["gop_start_offset"], targets[0]["gop_end_offset"], 1),
        (targets[10]["gop_start_offset"], targets[10]["gop_end_offset"], 1),
    ]
    _, _, separate = plan_requests(frames_uri, [req("b0", 0, 0), req("b1", 0, 5)])
    assert len(separate) == 2 and {r["batch_id"] for r in separate} == {"b0", "b1"}
    _, _, adjacent = plan_requests(frames_uri, [req("b0", 0, 0), req("b0", 1, 5)])
    assert [(r["read_start"], r["read_end"], r["n_gops"]) for r in adjacent] == [
        (targets[0]["gop_start_offset"], targets[5]["gop_end_offset"], 2)]


def test_media_engine_path_fails_closed_without_fork(monkeypatch):
    """E 预检两道 fail-closed，在开源 Lance（xarch）与 media fork（xmedia）两种环境下都显式构造：
    没有 read_frames_batch → 拒绝；有该方法但缺 media-reference 表 / 引擎参数 → 拒绝。"""
    import lance
    from runner.ad_video_gop_dataloader import MediaEnginePreflightError, media_engine_preflight
    monkeypatch.delattr(lance.LanceDataset, "read_frames_batch", raising=False)
    with pytest.raises(MediaEnginePreflightError, match="read_frames_batch"):
        media_engine_preflight(None, None)
    monkeypatch.undo()
    if getattr(lance.LanceDataset, "read_frames_batch", None) is None:   # 开源 Lance：补一个占位方法
        monkeypatch.setattr(lance.LanceDataset, "read_frames_batch", lambda self, *a, **k: None, raising=False)
    with pytest.raises(MediaEnginePreflightError, match="--media-uri"):
        media_engine_preflight(None, None)


def _git_repo_with_two_commits(root: Path) -> tuple[str, str]:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], text=True, capture_output=True, check=True).stdout.strip()
    root.mkdir()
    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "baseline")
    baseline = git("rev-parse", "HEAD")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "child")
    return baseline, git("rev-parse", "HEAD")


def test_media_engine_generation_requires_exact_baseline(tmp_path, monkeypatch):
    import runner.ad_video_gop_dataloader as dl
    baseline, child = _git_repo_with_two_commits(tmp_path / "fork")
    monkeypatch.setattr(dl, "MEDIA_ENGINE_CURRENT_COMMIT", baseline)
    assert dl.media_engine_generation(tmp_path / "fork", baseline) == "current"
    assert dl.media_engine_generation(tmp_path / "fork", baseline[:8]) == "current"
    # 包含基线的后代提交也不是正式基线
    assert dl.media_engine_generation(tmp_path / "fork", child) == "legacy"
    with pytest.raises(dl.MediaEnginePreflightError, match="解析不到提交"):
        dl.media_engine_generation(tmp_path / "fork", "0" * 40)


def test_media_build_stamp_is_recorded_not_required(tmp_path):
    from runner.ad_video_gop_dataloader import verify_media_build_stamp
    actual = {"fork_commit": "c" * 40, "python_extension_sha256": "e" * 64, "engine_sha256": "a" * 64}
    stamp = tmp_path / "media_fork_build.json"
    stamp.write_text(json.dumps({"source_rev": "c" * 40, "dirty": False, "python_extension_sha256": "e" * 64,
                                 "engine_sha256": "a" * 64}), encoding="utf-8")
    ok = verify_media_build_stamp({"build_stamp_path": str(stamp)}, actual)
    assert ok["source_rev"] == "c" * 40 and ok["_mismatch"] is None
    assert verify_media_build_stamp({}, actual) is None                       # 没有构建戳：不拒绝
    swapped = verify_media_build_stamp({"build_stamp_path": str(stamp)}, {**actual, "engine_sha256": "b" * 64})
    assert set(swapped["_mismatch"]) == {"engine_sha256"}                      # 差异如实记录
    no_git = verify_media_build_stamp({"build_stamp_path": str(stamp)}, {**actual, "fork_commit": None})
    assert set(no_git["_mismatch"]) == {"source_rev"}



def test_media_decoder_threads_must_match_on_both_routes():
    from runner.ad_video_gop_dataloader import MediaEnginePreflightError, check_media_decoder_threads
    assert check_media_decoder_threads(1, "current", None) is None
    assert check_media_decoder_threads(4, "current", "4") == "4"
    with pytest.raises(MediaEnginePreflightError, match="线程档不对等"):
        check_media_decoder_threads(1, "current", "4")      # 只钉了引擎
    with pytest.raises(MediaEnginePreflightError, match="线程档不对等"):
        check_media_decoder_threads(4, "current", None)     # 只钉了 PyAV
    with pytest.raises(MediaEnginePreflightError, match="只能跑默认档"):
        check_media_decoder_threads(4, "legacy", "4")
    assert check_media_decoder_threads(1, "legacy", None) is None


def test_exec_config_thread_tier_bounds():
    from runner.ad_video_gop_dataloader import ExecConfig
    with pytest.raises(ValueError, match="64"):
        ExecConfig(decode_threads=65).validate()
