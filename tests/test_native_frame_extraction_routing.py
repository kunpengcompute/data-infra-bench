"""原生取帧只接 all_keyframes；其余采样方式回落到 UDF，不能静默退化成全部关键帧。"""
import pytest

pytest.importorskip("daft")
from runner.pipeline_builder import _apply_native_video_extract_frames, _native_frame_extraction_supported  # noqa: E402


def _step(method=None, op="video_extract_frames_mapper"):
    params = {} if method is None else {"frame_sampling_method": method}
    return {"dj_ops": op, "category": "mapper", "params": params}


def test_only_all_keyframes_takes_the_native_path():
    assert _native_frame_extraction_supported(_step())
    assert _native_frame_extraction_supported(_step("all_keyframes"))
    assert not _native_frame_extraction_supported(_step("uniform"))
    assert not _native_frame_extraction_supported(_step("all_keyframes", op="video_resize_resolution_mapper"))


def test_native_path_rejects_other_sampling_methods_before_reading():
    import daft

    df = daft.from_pydict({"file_path": ["/nonexistent.mp4"]})
    with pytest.raises(ValueError, match="all_keyframes"):
        _apply_native_video_extract_frames(df, "file_path", {"frame_sampling_method": "uniform"})
