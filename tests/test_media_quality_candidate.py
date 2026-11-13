import subprocess

import numpy as np
import pytest

from ops import image_ops as image
from runner.media_quality_candidate import observe_rows


def test_image_bytes_and_paths_match_through_residual_udfs(tmp_path):
    import cv2

    pixels = np.zeros((16, 24, 3), dtype=np.uint8)
    pixels[:, 12:] = 255
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    path = tmp_path / "image.png"
    path.write_bytes(encoded.tobytes())
    blob = path.read_bytes()
    for source in (str(path), blob, bytearray(blob), memoryview(blob)):
        assert image.dj_image_shape_ok(source, min_width=24, max_width=24)
        assert image.dj_image_aspect_ratio_ok(source, min_ratio=1.5, max_ratio=1.5)
        assert image.dj_image_size_ok(source, min_size=len(blob), max_size=len(blob))
        assert image.dj_image_blur(source) == source
    assert image.image_dedup_key(str(path)) == image.image_dedup_key(blob)
    assert image.image_quality_record(str(path)) == image.image_quality_record(blob)
    assert image.image_quality_record(blob)["blur_laplacian_variance"] > 0
    with pytest.raises(image.ImageUnreadableError):
        image.dj_image_blur(b"not an image")

    import daft
    from runner.pipeline_builder import _apply_execution_group

    # Exercise the actual native download boundary, not only a manually created Binary column.
    from runner.pipeline_builder import _apply_single_step
    df, field = _apply_single_step(daft.from_pydict({"url": [str(path)]}), "url",
                                   {"dj_ops": "download_file_mapper", "category": "mapper"},
                                   native_expressions=True)
    for i, (op, category) in enumerate((("image_shape_filter", "filter"),
                                      ("image_aspect_ratio_filter", "filter"),
                                      ("image_size_filter", "filter"), ("image_blur_mapper", "mapper"))):
        df, field = _apply_execution_group(df, field, category,
                                           [{"dj_ops": op, "category": category}], group_idx=i,
                                           native_length_filter=False, native_expressions=True)
    assert df.select(field).to_pydict()[field] == [blob]


def test_audio_error_is_recorded_not_filtered(monkeypatch):
    from ops import audio_ops
    monkeypatch.setattr(audio_ops, "_resolve_media_input", lambda p: p)
    monkeypatch.setattr(audio_ops, "_find_ffmpeg", lambda: "ffmpeg")

    def run(command, **kwargs):
        if command[command.index("-i") + 1] == "bad":
            raise subprocess.CalledProcessError(1, command, stderr="decode failed")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    rows = [{"source_id": "a", "file_path": "ok"}, {"source_id": "b", "file_path": "bad"}]
    result = observe_rows(rows, "audio")
    assert (result["input_rows"], result["success_rows"], result["failed_rows"]) == (2, 1, 1)
    assert result["results"][1]["source_id"] == "b"
    assert result["results"][1]["error_type"] == "CalledProcessError"
    assert result["results"][0]["implementation"].endswith("not_nmf_snr")
    # Legacy baseline is intentionally unchanged, including its known error behavior.
    assert audio_ops.dj_audio_nmf_snr_ok("bad") is False


def test_real_audio_decode_and_bad_input_are_distinguished(tmp_path):
    import wave

    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b"\0\0" * 1600)
    result = observe_rows([{"file_path": str(path)}, {"file_path": str(tmp_path / "missing.wav")}], "audio")
    assert result["success_rows"] == result["failed_rows"] == 1


def test_audio_cli_failure_status_and_evidence_are_preserved(tmp_path, monkeypatch):
    import json
    from runner.media_quality_candidate import main

    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps({"source_id": "missing", "file_path": str(tmp_path / "absent.wav")}) + "\n")
    out = tmp_path / "observed.json"
    monkeypatch.setattr("sys.argv", ["candidate", "--modality", "audio", "--input", str(source), "--out", str(out)])
    assert main() == 1
    result = json.loads(out.read_text())
    assert result["failed_rows"] == result["input_rows"] == 1
    assert result["results"][0]["source_id"] == "missing"


@pytest.mark.parametrize("blob", [b"", b"corrupt image", bytearray(), memoryview(b"")])
def test_empty_or_corrupt_binary_is_not_a_successful_image(blob):
    with pytest.raises(image.ImageUnreadableError):
        image.dj_image_blur(blob)
    with pytest.raises(image.ImageUnreadableError):
        image.image_dedup_key(blob)


@pytest.mark.parametrize("batch", [False, True])
def test_binary_null_mapper_preserves_explicit_row_and_batch_behavior(monkeypatch, batch):
    import daft
    import pyarrow as pa
    from runner.pipeline_builder import _apply_single_step
    monkeypatch.setattr("runner.pipeline_builder._batch_mapper_udf_enabled", lambda: batch)
    monkeypatch.setattr("runner.pipeline_builder._udf_parallel_opts", lambda: {})

    frame = daft.from_arrow(pa.table({"data": pa.array([None], type=pa.binary())}))
    frame, field = _apply_single_step(frame, "data", {"dj_ops": "image_blur_mapper", "category": "mapper"})
    if batch:
        assert frame.select(field).to_pydict()[field] == [None]
    else:
        with pytest.raises(Exception, match="ImageUnreadableError"):
            frame.select(field).to_pydict()
