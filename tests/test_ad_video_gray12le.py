"""GRAY12LE 测试线：像素格式、设置档、张量组装、引擎输出核对、B1 登记与统一入口（rgb24 线行为见其它测试）。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")

from runner import ad_video_common as common  # noqa: E402

_ROOT = Path(__file__).resolve().parents[1]


def test_gray12le_pixel_helpers_round_trip_and_resize():
    rng = np.random.default_rng(7)
    src = rng.integers(0, 4096, size=(18, 32), dtype=np.uint16)
    view = common.pixel_array(src.astype("<u2").tobytes(), 18, 32, "gray12le")
    assert view.shape == (18, 32) and view.dtype == np.dtype("<u2")
    assert np.array_equal(view, src)
    small = common.resize_pixels(view, 16, 9, "gray12le")
    assert small.shape == (9, 16) and small.dtype == np.dtype("<u2")
    assert int(small.max()) <= 4095
    assert np.array_equal(common.SharedResizer("gray12le")(view, 16, 9), small)
    # 同尺寸不缩放：原样拷贝
    assert np.array_equal(common.resize_pixels(view, 32, 18, "gray12le"), view)
    with pytest.raises(ValueError):
        common.pixel_spec("yuv420p")


def test_frame_pixels_keeps_gray12le_samples():
    a = np.arange(64 * 16, dtype=np.uint16).reshape(16, 64) % 4096
    frame = av.VideoFrame.from_ndarray(a, format="gray12le")
    assert common.frame_pixels(frame, "gray12le") == a.astype("<u2").tobytes()


def test_load_video_tier_selects_profile_encoder_and_separate_freeze():
    cfg = _ROOT / "configs" / "ad_video_tiers.json"
    rgb = common.load_video_tier(cfg, "s0", "v1.0-mini")
    gray = common.load_video_tier(cfg, "s0", "v1.0-mini", profile="gray12le")
    assert rgb["encoder"]["pix_fmt"] == "yuv420p" and rgb["output_pixel_format"] == "rgb24"
    assert gray["encoder"]["pix_fmt"] == "gray12le" and gray["encoder"]["backend"] == "pyav"
    assert gray["output_pixel_format"] == "gray12le"
    # GOP 规则与 rgb24 线相同；冻结 rollup 分开记
    assert gray["encoder"]["gop_size"] == rgb["encoder"]["gop_size"]
    assert "pools=none" in gray["encoder"]["x265_params"]
    tier = json.loads(cfg.read_text(encoding="utf-8"))["tiers"]["s0"]
    assert "bag_rollup_sha256" in tier["profiles"]["gray12le"]     # 公开版不附冻结值，两线各自冻结
    assert gray["bag_rollup_sha256"] == tier["profiles"]["gray12le"]["bag_rollup_sha256"]
    with pytest.raises(ValueError):
        common.load_video_tier(cfg, "s0", "v1.0-mini", profile="gray10le")


def _items(h: int, w: int, hist: int = 3, cams=common.CAMERAS):
    out, slot = [], 0
    for hi in range(hist):
        for cam in cams:
            px = np.full((h, w), 100 * hi + slot, dtype=np.uint16)
            out.append({"batch_id": "b", "slot": slot, "shape": "t10", "requested_sample_token": "s",
                        "history_index": hi, "camera_id": cam, "stream_id": cam, "frame_seq_id": slot,
                        "gop_id": 0, "width": w, "height": h, "status": "ok", "failure_code": None,
                        "rgb": px.astype("<u2").tobytes()})
            slot += 1
    return out


def test_assemble_resized_gray_tensor_has_no_channel_axis():
    from runner.ad_video_gop_dataloader import assemble_resized
    items = _items(9, 16)
    items[4]["status"], items[4]["rgb"] = "failed", None
    a = assemble_resized(items, 8, 4, pixel_format="gray12le")
    assert a["tensor"].shape == (3, 6, 4, 8) and a["tensor"].dtype == np.dtype("<u2")
    assert a["layout"] == "history,camera,height,width"
    assert a["tensor"].flags["C_CONTIGUOUS"]
    assert not a["valid"][4] and a["valid"].sum() == 17
    assert int(a["tensor"].reshape(18, 4, 8)[4].max()) == 0
    # 比对用 sha 在停表后由 driver 重算，不在 worker 计时窗口里算
    assert all(m["rgb_sha256"] is None for m in a["meta"])
    assert a["seg"]["conversions_resize"] == 17


def test_assemble_tensors_driver_path_gray():
    from runner.ad_video_gop_dataloader import assemble_tensors
    items = _items(4, 8)
    reqs = [{k: it[k] for k in ("batch_id", "slot", "history_index", "camera_id")} for it in items]
    views = [memoryview(it["rgb"]) for it in items]
    meta = [{k: v for k, v in it.items() if k != "rgb"} for it in items]
    t = assemble_tensors(reqs, meta, views, "gray12le")["b"]
    assert t["tensor"].shape == (3, 6, 4, 8) and t["layout"] == "history,camera,height,width"
    assert t["flat"].shape == (18, 4, 8)


def _media_frame(fmt: str, width: int, height: int, stride: int, bpp: int):
    rows = b"".join(bytes([r]) * (width * bpp) + b"\0" * (stride - width * bpp) for r in range(height))
    plane = SimpleNamespace(rows=height, stride=stride, width_bytes=width * bpp, data=rows)
    return SimpleNamespace(pixel_format=fmt, planes=[plane], width=width, height=height)


def test_engine_pixel_bytes_checks_format_and_strips_padding():
    from runner.ad_video_gop_dataloader import _media_pixel_bytes
    frame = _media_frame("gray12le", 4, 3, 16, 2)
    got = _media_pixel_bytes(frame, "gray12le")
    assert got == b"".join(bytes([r]) * 8 for r in range(3))
    with pytest.raises(ValueError):
        _media_pixel_bytes(_media_frame("rgb24", 4, 3, 12, 3), "gray12le")
    with pytest.raises(ValueError):
        _media_pixel_bytes(frame, "rgb24")


def test_engine_output_format_must_match_ingest():
    from runner.ad_video_gop_dataloader import MediaEnginePreflightError, check_media_output_format
    assert check_media_output_format("rgb24", None) is None
    assert check_media_output_format("rgb24", "rgb24") == "rgb24"
    assert check_media_output_format("gray12le", "gray12le") == "gray12le"
    for fmt, env in (("gray12le", None), ("gray12le", "rgb24"), ("rgb24", "gray12le")):
        with pytest.raises(MediaEnginePreflightError):
            check_media_output_format(fmt, env)


def test_gray_engine_commit_is_separate_from_rgb_baseline():
    from runner import ad_video_gop_dataloader as dl
    assert dl.media_engine_commit_for("rgb24") == dl.MEDIA_ENGINE_CURRENT_COMMIT
    assert dl.media_engine_commit_for("gray12le") == dl.MEDIA_ENGINE_GRAY12LE_COMMIT
    assert dl.MEDIA_ENGINE_GRAY12LE_COMMIT != dl.MEDIA_ENGINE_CURRENT_COMMIT


def test_gray_b1_is_registered_and_refuses_other_source(tmp_path):
    from runner import ad_video_b1_container as b1c
    fake = tmp_path / "official.py"
    fake.write_text("def read_frames_batch_b1(ds, reqs):\n    return []\n", encoding="utf-8")
    assert b1c.OFFICIAL_SHA256_BY_FORMAT["gray12le"] == "ea790811cd24adb0c516c94c5fd1a7fd331b4741cbccee1d0ef310a582abe63e"
    assert b1c.OFFICIAL_SHA256_BY_FORMAT["gray12le"] != b1c.OFFICIAL_SHA256_BY_FORMAT["rgb24"]
    with pytest.raises(ValueError, match="不符"):
        b1c.load_official(fake, "gray12le")


def test_pyav_encoder_writes_closed_gop_12bit_monochrome(tmp_path):
    from scripts.data.build_nusc_h265_rosbag import _check_gops, _encode
    files = []
    for i in range(6):
        img = np.full((64, 96, 3), 20 * i, dtype=np.uint8)
        path = tmp_path / f"{i}.jpg"
        with av.open(str(path), "w", format="image2") as out:
            st = out.add_stream("mjpeg")
            st.width, st.height, st.pix_fmt = 96, 64, "yuvj420p"
            for packet in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuvj420p")):
                out.mux(packet)
            for packet in st.encode(None):
                out.mux(packet)
        files.append(str(path))
    cfg = json.loads((_ROOT / "configs" / "ad_video_tiers.json").read_text(encoding="utf-8"))
    enc = {**cfg["video_profiles"]["gray12le"]["encoder"], "preset": "ultrafast"}
    res = _encode({"encoder": enc, "files": files, "out": str(tmp_path / "s.hevc")})
    raw = Path(res["out"]).read_bytes()
    aus = common.split_access_units(raw)
    assert len(aus) == 6
    _check_gops(aus, enc["gop_size"], "unit")
    with av.open(res["out"], format="hevc") as c:
        frames = list(c.decode(video=0))
    assert len(frames) == 6 and frames[0].format.name == "gray12le"
    assert frames[0].to_ndarray().dtype == np.uint16


def test_gray_launch_task_resolves_without_b1_and_with_fb(tmp_path):
    from runner import ad_video_launch as launch
    task = _ROOT / "tasks" / "pipeline_ad_video.json"
    argv = ["--task", str(task), "--video-profile", "gray12le", "--nusc-root", str(tmp_path), "--media-python", "/x/python",
            "--media-fork-root", str(tmp_path), "--fb-media-engine-path", "/x/FB.so",
            "--out-dir", str(tmp_path / "out"), "--tables-dir", str(tmp_path), "--dry-run"]
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert launch.main(argv) == 0
    plan = json.loads(buf.getvalue())
    cmd = plan["command"]
    assert plan["pipeline_id"] == "pipeline_ad_video_gray12le"
    assert cmd[cmd.index("--video-profile") + 1] == "gray12le"
    assert "--official" not in cmd and "--fb-media-engine-path" in cmd
    assert plan["config"]["rounds"] == 3                       # gray line default from video_profiles.gray12le
    assert plan["config"]["task_id"] == "pipeline_ad_video_gray12le@v1"


def _dry_plan(argv):
    from runner import ad_video_launch as launch
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert launch.main(argv) == 0
    return json.loads(buf.getvalue())


def test_one_task_one_switch_rgb24_default_unchanged(tmp_path):
    """Same task file: no switch (or --video-profile rgb24) gives the accepted RGB24 launch; only the switch changes."""
    base = ["--task", str(_ROOT / "tasks" / "pipeline_ad_video.json"), "--nusc-root", str(tmp_path),
            "--media-python", "/x/python", "--media-fork-root", str(tmp_path), "--official", "/x/official.py",
            "--out-dir", str(tmp_path / "o"), "--tables-dir", str(tmp_path), "--dry-run"]
    default, explicit = _dry_plan(base), _dry_plan(base + ["--video-profile", "rgb24"])
    assert default == explicit
    assert default["pipeline_id"] == "pipeline_ad_video" and default["config"]["task_id"] == "pipeline_ad_video@v2"
    assert default["config"]["video_profile"] == "rgb24" and default["config"]["rounds"] == 1
    assert "--video-profile" not in default["command"]
    gray = _dry_plan(base + ["--video-profile", "gray12le", "--rounds", "2"])
    assert gray["config"]["rounds"] == 2                       # command line still wins over the line default
    assert gray["command"][gray["command"].index("--video-profile") + 1] == "gray12le"
    assert not (_ROOT / "tasks" / "pipeline_ad_video_gray12le.json").exists()


def test_primary_launcher_passes_video_profile(tmp_path):
    from argparse import Namespace
    from runner import primary_launch as P
    row = next(r for r in P.load_inventory() if r["id"] == "ads")
    budget = {"profile": "smoke", "ray_cpus": 4}
    common = dict(nusc_root=tmp_path, media_python=tmp_path / "py", media_fork_root=tmp_path, out_dir=tmp_path,
                  tables_dir=None, tier=None, sample_count=None, media_engine_path=None, media_importer=None,
                  fb_media_engine_path=None)
    with pytest.raises(ValueError, match="official"):
        P.command_for(row, Namespace(**common, official=None, video_profile=None), budget)
    rgb = P.command_for(row, Namespace(**common, official=tmp_path / "official.py", video_profile=None), budget)
    assert "--video-profile" not in rgb and "--official" in rgb
    gray = P.command_for(row, Namespace(**common, official=None, video_profile="gray12le"), budget)
    assert gray[gray.index("--video-profile") + 1] == "gray12le" and "--official" not in gray


def test_rgb_launch_still_requires_official(tmp_path):
    from runner import ad_video_launch as launch
    argv = ["--task", str(_ROOT / "tasks" / "pipeline_ad_video.json"), "--nusc-root", str(tmp_path),
            "--media-python", "/x/python", "--media-fork-root", str(tmp_path), "--out-dir", str(tmp_path / "o"),
            "--tables-dir", str(tmp_path), "--dry-run"]
    with pytest.raises(SystemExit):
        launch.main(argv)
