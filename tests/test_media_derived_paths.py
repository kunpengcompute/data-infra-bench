"""媒体派生产物路径：定长哈希名 + .dj_derived 隔离 + manifest 排除。

复现并堵住 audio_asr_prep 在 ARM 崩的根因（__op 后缀逐轮累加 → 文件名超 255 → ffmpeg
exit 220）。纯路径逻辑，dev 直接真跑，不需 ffmpeg/daft。
"""
from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("mod_name", ["ops.audio_ops", "ops.video_ops"])
def test_output_path_bounded_and_non_compounding(mod_name, tmp_path):
    mod = importlib.import_module(mod_name)
    src = tmp_path / "1089-134686-0000.flac"
    src.write_bytes(b"x")

    # 链式套 12 次（远超任何 pipeline 的算子数）：basename 必须恒定长度、永不累加。
    p = str(src)
    names = []
    for _ in range(12):
        p = mod._output_path(p, "audio_silenceremove")
        import os
        names.append(os.path.basename(p))
        assert ".dj_derived" in p
        assert len(os.path.basename(p)) < 80  # 定长哈希名，不随链增长

    # 不嵌套：所有派生产物落在同一个 .dj_derived 目录（无 .dj_derived/.dj_derived）
    import os
    assert os.path.basename(os.path.dirname(p)) == ".dj_derived"
    assert ".dj_derived/.dj_derived" not in p
    # 链末 basename 长度 == 链首 basename 长度（严格不累加）
    assert len(names[0]) == len(names[-1])


@pytest.mark.parametrize("mod_name", ["ops.audio_ops", "ops.video_ops"])
def test_output_path_deterministic(mod_name, tmp_path):
    mod = importlib.import_module(mod_name)
    src = str(tmp_path / "a.wav")
    assert mod._output_path(src, "audio_wrapped") == mod._output_path(src, "audio_wrapped")


def test_video_wrapped_reexecutes_and_isolated_by_params_and_run(monkeypatch, tmp_path):
    """媒体派生绝不能把预热/旧 run 的文件当作本轮结果。"""
    from ops import video_ops

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"input")
    calls: list[list[str]] = []

    monkeypatch.setenv("VOLC_MEDIA_RUN_ID", "run-one")
    monkeypatch.setenv("VOLC_MEDIA_DERIVED_DIR", str(tmp_path / "run-derived"))
    monkeypatch.setattr(video_ops, "_find_ffmpeg", lambda: "ffmpeg")

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        # 模拟 ffmpeg 留下成功产物；第二次调用必须不能因文件存在而跳过。
        Path(cmd[-1]).write_bytes(b"output")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(video_ops.subprocess, "run", fake_run)

    first = video_ops.dj_video_ffmpeg_wrapped(str(src), filter_name="null", filter_kwargs={})
    second = video_ops.dj_video_ffmpeg_wrapped(str(src), filter_name="null", filter_kwargs={})
    changed_params = video_ops.dj_video_ffmpeg_wrapped(str(src), filter_name="hflip", filter_kwargs={})
    monkeypatch.setenv("VOLC_MEDIA_RUN_ID", "run-two")
    next_run = video_ops.dj_video_ffmpeg_wrapped(str(src), filter_name="null", filter_kwargs={})

    assert len(calls) == 4
    assert first != second  # 同一 run 的每次调用也各有独立产物，避免并发写冲突。
    assert str(tmp_path / "run-derived") in first
    assert changed_params != first
    assert next_run != first
    assert ["-vf", "null"] == calls[0][calls[0].index("-vf"):calls[0].index("-vf") + 2]
    assert calls[0][calls[0].index("-map"):calls[0].index("-map") + 2] == ["-map", "0:v:0"]


def test_ffmpeg_wrapped_rejects_dj_ignored_global_args_and_matches_noop(tmp_path):
    from ops import audio_ops, video_ops

    src = str(tmp_path / "source.media")
    Path(src).write_bytes(b"input")

    with pytest.raises(ValueError, match="global_args"):
        video_ops.dj_video_ffmpeg_wrapped(src, filter_name="null", global_args=["-an"])
    with pytest.raises(ValueError, match="global_args"):
        audio_ops.dj_audio_ffmpeg_wrapped(src, filter_name="anull", global_args=["-ar", "16000"])
    assert video_ops.dj_video_ffmpeg_wrapped(src) == src
    assert audio_ops.dj_audio_ffmpeg_wrapped(src) == src


def test_audio_aformat_uses_filter_not_output_options(monkeypatch, tmp_path):
    from ops import audio_ops

    src = tmp_path / "source.wav"
    src.write_bytes(b"input")
    command: list[str] = []
    monkeypatch.setenv("VOLC_MEDIA_DERIVED_DIR", str(tmp_path / "run-derived"))
    monkeypatch.setattr(audio_ops, "_find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(audio_ops, "_assert_audio_output_valid", lambda *_args: None)

    def fake_run(cmd, **_kwargs):
        command.extend(cmd)
        Path(cmd[-1]).write_bytes(b"output")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(audio_ops.subprocess, "run", fake_run)
    audio_ops.dj_audio_ffmpeg_wrapped(
        str(src), filter_name="aformat",
        filter_kwargs={"sample_rates": 16000, "channel_layouts": "mono"},
    )
    assert command[command.index("-af") + 1] == "aformat=sample_rates=16000:channel_layouts=mono"
    assert "-ar" not in command and "-ac" not in command
    assert str(tmp_path / "run-derived") in command[-1]


def test_video_resize_in_range_returns_input_without_copy(monkeypatch, tmp_path):
    from ops import video_ops

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"input")
    monkeypatch.setattr(video_ops, "_find_ffprobe", lambda: "ffprobe")
    monkeypatch.setattr(
        video_ops.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, "640,480\n", ""),
    )
    monkeypatch.setattr(video_ops, "_run_ffmpeg", lambda *_args, **_kwargs: pytest.fail("must not transcode"))

    assert video_ops.dj_video_resize_resolution(
        str(src), min_width=1, max_width=1280, min_height=1, max_height=720
    ) == str(src)


def test_video_resize_reexecutes_without_reusing_derived_file(monkeypatch, tmp_path):
    from ops import video_ops

    src = tmp_path / "oversized.mp4"
    src.write_bytes(b"input")
    calls: list[str] = []
    monkeypatch.setattr(video_ops, "_find_ffprobe", lambda: "ffprobe")
    monkeypatch.setattr(
        video_ops.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, "1920,1080\n", ""),
    )

    def fake_run(_input, output, **_kwargs):
        calls.append(output)
        Path(output).write_bytes(b"output")
        return output

    monkeypatch.setattr(video_ops, "_run_ffmpeg", fake_run)

    first = video_ops.dj_video_resize_resolution(str(src), max_width=1280, max_height=720)
    second = video_ops.dj_video_resize_resolution(str(src), max_width=1280, max_height=720)

    assert calls == [first, second]
    assert first != second


def test_manifest_builder_excludes_derived():
    from scripts.data.build_file_manifest_dataset import _is_derived
    from pathlib import Path

    assert _is_derived(Path("/d/librispeech/x/.dj_derived/audio_atrim__abc.flac"))
    assert _is_derived(Path("/d/librispeech/x/1089__audio_wrapped__audio_atrim.flac"))  # 旧版残留
    assert _is_derived(Path("/d/msrvtt/v__video_resize.mp4"))
    assert not _is_derived(Path("/d/librispeech/x/1089-134686-0000.flac"))  # 真实源文件
