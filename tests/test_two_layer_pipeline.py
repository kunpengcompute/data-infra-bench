"""partition_video_pipeline 纯切分单测（不依赖 daft）。

验证按算子层（非文本位置）切 object/fanout/derived，motion 归对象层且在 fan-out 前，
未知算子 loud fail，缺 fan-out loud fail。
"""
from __future__ import annotations

import unittest

from runner.two_layer_pipeline import op_layer, partition_video_pipeline


def _p(dj):
    return {"dj_ops": dj, "category": "mapper"}


class OpLayerTest(unittest.TestCase):
    def test_layers(self):
        self.assertEqual(op_layer("video_extract_frames_mapper"), "fanout")
        self.assertEqual(op_layer("video_motion_score_filter"), "object")
        self.assertEqual(op_layer("video_resize_resolution_mapper"), "object")
        self.assertEqual(op_layer("video_aesthetics_filter"), "derived")

    def test_unknown_op_loud_fails(self):
        with self.assertRaises(KeyError):
            op_layer("some_new_video_op")


class PartitionTest(unittest.TestCase):
    def test_video_clip_etl_canonical_shape(self):
        # 注意：motion 在 JSON 里写在 extract 之后，但必须被归到 object 段（fan-out 前）
        pipe = [
            _p("video_ffmpeg_wrapped_mapper"),
            _p("video_resize_resolution_mapper"),
            _p("video_duration_filter"),
            _p("video_resolution_filter"),
            _p("video_extract_frames_mapper"),
            _p("video_motion_score_filter"),
        ]
        st = partition_video_pipeline(pipe)
        obj = [s["dj_ops"] for s in st.object_steps]
        self.assertEqual(obj, [
            "video_ffmpeg_wrapped_mapper", "video_resize_resolution_mapper",
            "video_duration_filter", "video_resolution_filter", "video_motion_score_filter"])
        self.assertEqual(st.fanout_step["dj_ops"], "video_extract_frames_mapper")
        self.assertEqual(st.derived_steps, [])  # 无真实 frame 级算子

    def test_video_vectorize_cpu_shape(self):
        pipe = [
            _p("video_duration_filter"),
            _p("video_resolution_filter"),
            _p("video_extract_frames_mapper"),
            _p("video_motion_score_filter"),
        ]
        st = partition_video_pipeline(pipe)
        self.assertEqual([s["dj_ops"] for s in st.object_steps],
                         ["video_duration_filter", "video_resolution_filter", "video_motion_score_filter"])
        self.assertEqual(st.derived_steps, [])

    def test_write_lance_ignored(self):
        pipe = [_p("video_extract_frames_mapper"),
                {"dj_ops": "write_lance", "category": "sink", "params": {}}]
        st = partition_video_pipeline(pipe)
        self.assertEqual(st.object_steps, [])
        self.assertEqual(st.derived_steps, [])

    def test_missing_fanout_loud_fails(self):
        with self.assertRaises(ValueError):
            partition_video_pipeline([_p("video_duration_filter")])

    def test_two_fanout_loud_fails(self):
        with self.assertRaises(ValueError):
            partition_video_pipeline([_p("video_extract_frames_mapper"),
                                      _p("video_extract_frames_mapper")])


class ScriptImportTest(unittest.TestCase):
    def test_run_two_layer_video_help(self):
        import subprocess
        import sys
        from pathlib import Path
        repo = Path(__file__).resolve().parents[1]
        r = subprocess.run([sys.executable, "scripts/pipelines/run_two_layer_video.py", "--help"],
                           cwd=repo, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue("two-layer" in (r.stdout + r.stderr).lower() or "usage" in r.stdout.lower())


if __name__ == "__main__":
    unittest.main()
