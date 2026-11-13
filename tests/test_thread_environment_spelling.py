"""Publishing must not damage canonical thread-control names."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"}


def test_performance_profiles_and_capture_use_canonical_environment_names():
    for name in ("arch_fair", "fair_e2e", "scale", "smoke", "attribution", "engine_best"):
        profile = json.loads((ROOT / f"configs/perf_lock/{name}.json").read_text())
        assert set(profile["required_thread_env"]) == CANONICAL
    capture = (ROOT / "scripts/capture/bench_capture.sh").read_text()
    assert all(f"export {name}=" in capture for name in CANONICAL)


def test_vector_and_media_thread_identity_names_remain_canonical():
    from runner.vector_bench_resources import thread_env
    env = thread_env(4)
    assert env["LANCE_CPU_THREADS"] == env["LANCE_IO_THREADS"] == "4"
    from runner.ad_video_gop_dataloader import MEDIA_DECODER_THREADS_ENV
    assert MEDIA_DECODER_THREADS_ENV == "LANCE_FFMPEG_DECODER_THREADS"
