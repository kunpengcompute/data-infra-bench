"""audio 两层表纯逻辑单测（不依赖 daft/lance/ffmpeg）：

对象层分类 loud fail、确定性 plan、物理行组装（monkeypatch ffmpeg）、dry-run metadata-only。
真 ffmpeg 切片 + daft/lance 物化是 IO 边界，不在此验证。
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from runner import two_layer_audio as tla

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC_1S = {"strategy": "fixed_interval_ms", "interval_ms": 1000}


def _p(dj):
    return {"dj_ops": dj, "category": "mapper"}


class OpLayerTest(unittest.TestCase):
    def test_audio_ops_are_object_layer(self):
        for op in ("audio_ffmpeg_wrapped_mapper", "audio_duration_filter", "audio_nmf_snr_filter"):
            self.assertEqual(tla.audio_op_layer(op), "object")

    def test_unknown_or_video_op_loud_fails(self):
        with self.assertRaises(KeyError):
            tla.audio_op_layer("video_extract_frames_mapper")
        with self.assertRaises(KeyError):
            tla.audio_op_layer("some_new_audio_op")

    def test_partition_all_object_skips_sink(self):
        pipe = [_p("audio_ffmpeg_wrapped_mapper"), _p("audio_duration_filter"),
                {"dj_ops": "write_lance", "category": "sink"}]
        st = tla.partition_audio_pipeline(pipe)
        self.assertEqual([s["dj_ops"] for s in st.object_steps],
                         ["audio_ffmpeg_wrapped_mapper", "audio_duration_filter"])


class PlanTest(unittest.TestCase):
    def test_fixed_interval_plan_and_fields(self):
        obj = {"object_id": "a", "file_path": "/de/a.flac"}
        segs = tla.plan_object_segments(obj, _SPEC_1S, duration_ms=2500)  # 1000ms 窗 → ceil(2.5)=3
        self.assertEqual(len(segs), 3)
        self.assertEqual(segs[0]["start_ms"], 0)
        self.assertEqual(segs[0]["end_ms"], 1000)
        self.assertEqual(segs[2]["end_ms"], 2500)  # 尾段截到 duration
        self.assertTrue(all(s["modality"] == "audio" for s in segs))
        self.assertTrue(all(s["parent_id"] == "a" for s in segs))

    def test_keyframe_spec_rejected(self):
        with self.assertRaises(ValueError):
            tla.plan_object_segments({"object_id": "a", "file_path": "/x"},
                                     {"strategy": "keyframe"}, duration_ms=1000)

    def test_build_plan_uses_processed_duration(self):
        survivors = [{"object_id": "a", "file_path": "/de/a.flac"},
                     {"object_id": "b", "file_path": "/de/b.flac"}]
        durs = {"/de/a.flac": 1500, "/de/b.flac": 3000}
        plan = tla.build_audio_plan(survivors, _SPEC_1S, duration_fn=lambda p: durs[p])
        # a: ceil(1.5)=2, b: ceil(3.0)=3 → 5 段
        self.assertEqual(len(plan), 5)
        by_parent = tla.audio_segment_rows_by_parent(plan)
        self.assertEqual(by_parent, {"a": 2, "b": 3})


class MaterializeTest(unittest.TestCase):
    def test_physical_rows_have_full_metadata(self):
        plan = [{"parent_id": "a", "segment_index": 0, "start_ms": 0, "end_ms": 1000,
                 "spec_fingerprint": "fp", "modality": "audio", "source_file_path": "/de/a.flac"}]

        def _fake_slice(src, start, end, out):
            return {"segment_path": out, "segment_bytes": 4321,
                    "segment_duration_ms": end - start, "segment_sha256": "deadbeef"}

        rows = tla.materialize_plan_physical(plan, "/tmp/seg", slice_fn=_fake_slice)
        self.assertEqual(set(rows[0]), set(tla.AUDIO_SEGMENT_FIELDS))
        self.assertEqual(rows[0]["segment_bytes"], 4321)
        self.assertTrue(rows[0]["segment_path"].endswith("seg_0000.flac"))
        self.assertEqual(rows[0]["segment_sha256"], "deadbeef")

    def test_dry_run_plan_leaves_physical_fields_empty(self):
        plan = [{"parent_id": "a", "segment_index": 0, "start_ms": 0, "end_ms": 1000,
                 "spec_fingerprint": "fp", "modality": "audio", "source_file_path": "/de/a.flac"}]

        def _boom(*a, **k):
            raise AssertionError("dry-run 不该切片")

        rows = tla.materialize_plan_physical(plan, "/tmp/seg", slice_fn=_boom, dry_run_plan=True)
        self.assertIsNone(rows[0]["segment_path"])
        self.assertIsNone(rows[0]["segment_bytes"])
        self.assertEqual(rows[0]["segment_duration_ms"], 1000)


class FanoutPartitionsTest(unittest.TestCase):
    def test_fat_partitions_not_over_split(self):
        # 319 段、CPU 充足 → ceil(319/24)=14 胖分区（而非旧 min(319,cpu) 的上百个 1 行分区）
        self.assertEqual(tla._default_fanout_partitions(319, cpu=64), 14)

    def test_capped_by_cpu(self):
        self.assertEqual(tla._default_fanout_partitions(319, cpu=8), 8)

    def test_small_workload_single_partition(self):
        self.assertEqual(tla._default_fanout_partitions(10, cpu=64), 1)   # ceil(10/24)=1
        self.assertEqual(tla._default_fanout_partitions(0, cpu=64), 1)


class ScriptImportTest(unittest.TestCase):
    def test_audio_cli_help(self):
        r = subprocess.run([sys.executable, "scripts/pipelines/run_two_layer_audio.py", "--help"],
                           cwd=_REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue("audio" in (r.stdout + r.stderr).lower())


def _has_ffmpeg() -> bool:
    try:
        from ops.audio_ops import _find_ffmpeg
        _find_ffmpeg()
        return True
    except Exception:
        return False


class AudioObjectStageIsolationTest(unittest.TestCase):
    """对象层逐行失败隔离(silenceremove 产空 mp3 → atrim 崩 → 整批 abort)。"""

    def test_classify_audio_failure(self):
        self.assertEqual(tla._classify_audio_failure("产物时长为 0"), tla.AUDIO_OBJ_FAIL_EMPTY)
        self.assertEqual(tla._classify_audio_failure("Failed to find two consecutive MPEG audio frames"),
                         tla.AUDIO_OBJ_FAIL_EMPTY)
        self.assertEqual(tla._classify_audio_failure("ffmpeg failed (exit 1): ..."), tla.AUDIO_OBJ_FAIL_FFMPEG)
        self.assertEqual(tla._classify_audio_failure("something else"), tla.AUDIO_OBJ_FAIL_OP_ERROR)

    def test_chain_empty_src_input_missing(self):
        # 空源路径:纯逻辑,不碰 ffmpeg → input_missing 失败分流
        r = tla.run_audio_object_chain("", [{"dj_ops": "audio_ffmpeg_wrapped_mapper", "params": {}}])
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["failure_code"], tla.AUDIO_OBJ_FAIL_INPUT_MISSING)

    def test_output_validation_empty_file(self):
        # ffmpeg 退 0 但产物空(getsize<=0)→ loud-fail(不需 ffmpeg,纯 getsize 检查)
        import tempfile
        from ops.audio_ops import _assert_audio_output_valid
        p = str(Path(tempfile.mkdtemp()) / "empty.mp3")
        open(p, "wb").close()
        with self.assertRaises(RuntimeError):
            _assert_audio_output_valid(p, "silenceremove")

    @unittest.skipUnless(_has_ffmpeg(), "需 ffmpeg 才能验坏片被隔离为 failed")
    def test_chain_isolates_bad_clip(self):
        # 坏 mp3(非法数据)→ 链逐行隔离为 failed(empty_or_invalid_output),不抛/不炸批
        import tempfile
        bad = str(Path(tempfile.mkdtemp()) / "bad.mp3")
        open(bad, "wb").write(b"\x00notmp3\xff" * 80)
        step = [{"dj_ops": "audio_ffmpeg_wrapped_mapper",
                 "params": {"filter_name": "atrim", "filter_kwargs": {"end": 1.0}}}]
        r = tla.run_audio_object_chain(bad, step)
        self.assertEqual(r["status"], "failed")                        # 关键:隔离为 failed,不抛/不炸批
        # 具体失败码随 ffmpeg 版本报错措辞略变,只要落在已知音频失败码内即可
        self.assertIn(r["failure_code"], (tla.AUDIO_OBJ_FAIL_EMPTY, tla.AUDIO_OBJ_FAIL_FFMPEG,
                                          tla.AUDIO_OBJ_FAIL_OP_ERROR))
        self.assertTrue(bool(r.get("detail")))                         # 带原因(可诊断)

    def test_object_stage_always_isolated_no_env_footgun(self):
        # 方案A(2026-08-18):对象层**永远**逐行隔离——已拔除 VOLC_AUDIO_ISOLATE=0 暗门与列式崩批路径。
        # 防回归:含静音/坏片的数据集默认必须"记失败不炸批",安全性不由 env 开关/bundle 版本决定。
        import inspect
        src = inspect.getsource(tla.run_audio_object_stage)
        self.assertNotIn("environ.get", src)             # 无 env 开关暗门(旧 VOLC_AUDIO_ISOLATE=0 读取已拔除)
        self.assertNotIn("_apply_single_step", src)      # 列式(单片 raise 穿透 UDF 崩批)路径已移除
        self.assertIn("run_audio_object_chain", src)     # 始终走逐行隔离


if __name__ == "__main__":
    unittest.main()
