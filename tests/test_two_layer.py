"""two_layer.build_segment_rows 纯函数单测（stdlib，可本地运行）。

验证 media_objects → 派生层 segment/frame 行的确定性展开、parent_id 回连、
时长口径（duration_ms / duration_s）、与 segmentation_contract 的可比性锚一致。
daft/lance 物化双写是 IO 边界，不在此验证。
"""
from __future__ import annotations

import unittest

from runner import segmentation_contract as sc
from runner.two_layer import build_segment_rows, segment_rows_by_parent


class BuildSegmentRowsTest(unittest.TestCase):
    _OBJS = [
        {"object_id": "v0", "modality": "video", "file_path": "/de/v0.mp4", "duration_ms": 10_000},
        {"object_id": "v1", "modality": "video", "file_path": "/de/v1.mp4", "duration_ms": 4_000},
    ]

    def test_fixed_count_fanout_and_parent_link(self):
        spec = {"strategy": "fixed_count", "count": 3}
        rows = build_segment_rows(self._OBJS, spec)
        self.assertEqual(len(rows), 6)  # 2 对象 × 3 段
        v0 = [r for r in rows if r["parent_id"] == "v0"]
        self.assertEqual([r["segment_index"] for r in v0], [0, 1, 2])
        self.assertTrue(all(r["file_path"] == "/de/v0.mp4" for r in v0))
        self.assertTrue(all(r["modality"] == "video" for r in v0))
        # spec_fingerprint 与 contract 一致（可比性锚）
        self.assertTrue(all(r["spec_fingerprint"] == sc.spec_fingerprint(spec) for r in rows))

    def test_uniform_fps_count_matches_plan(self):
        spec = {"strategy": "uniform_fps", "fps": 1}
        rows = build_segment_rows(self._OBJS, spec)
        # v0 10s @1fps = 10 帧；v1 4s @1fps = 4 帧
        counts = segment_rows_by_parent(rows)
        self.assertEqual(counts, {"v0": 10, "v1": 4})

    def test_duration_s_canonical_key(self):
        # canonical schema 用 duration_s（秒）
        objs = [{"sample_id": "a0", "modality": "audio", "file_path": "/de/a0.wav", "duration_s": 2.0}]
        rows = build_segment_rows(objs, {"strategy": "fixed_interval_ms", "interval_ms": 1000})
        self.assertEqual(len(rows), 2)  # 2000ms / 1000ms = 2 段
        self.assertEqual(rows[0]["parent_id"], "a0")  # sample_id 作 parent_id
        self.assertEqual((rows[0]["start_ms"], rows[0]["end_ms"]), (0, 1000))
        self.assertEqual((rows[1]["start_ms"], rows[1]["end_ms"]), (1000, 2000))

    def test_derived_rows_match_segment_plan_fingerprint(self):
        # 派生层 count 语义比对：两侧同源对象 + 同 spec → 派生计数逐对象相等
        spec = {"strategy": "fixed_count", "count": 5}
        a = segment_rows_by_parent(build_segment_rows(self._OBJS, spec))
        b = segment_rows_by_parent(build_segment_rows(self._OBJS, spec))
        rows_a = [{"object_id": k, "n": v} for k, v in a.items()]
        rows_b = [{"object_id": k, "n": v} for k, v in b.items()]
        self.assertEqual(
            sc.compare_derived_semantic(rows_a, rows_b, key="n", kind="count", id_key="object_id"), [])

    def test_keyframe_spec_rejected(self):
        with self.assertRaises(ValueError):
            build_segment_rows(self._OBJS, {"strategy": "keyframe"})


class LinkFramesToObjectsTest(unittest.TestCase):
    """keyframe 路径：read_video_frames 帧行 × media_objects → 带 parent_id 派生行（纯，无 daft/video）。"""

    _OBJS = [{"object_id": "v0", "modality": "video", "file_path": "/de/v0.mp4"}]
    # 模拟 read_video_frames 输出（读全帧后过滤 is_key_frame 的 3 个关键帧）
    _FRAMES = [
        {"path": "/de/v0.mp4", "frame_index": 0, "frame_time": 0.0, "is_key_frame": True},
        {"path": "/de/v0.mp4", "frame_index": 10, "frame_time": 0.333, "is_key_frame": True},
        {"path": "/de/v0.mp4", "frame_index": 20, "frame_time": 0.667, "is_key_frame": True},
    ]

    def test_frames_get_parent_id_and_time(self):
        from runner.two_layer import link_frames_to_objects
        rows = link_frames_to_objects(self._FRAMES, self._OBJS)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["parent_id"] == "v0" for r in rows))
        self.assertEqual([r["segment_index"] for r in rows], [0, 10, 20])
        self.assertEqual(rows[1]["start_ms"], 333)  # 0.333s → 333ms，瞬时 start==end
        self.assertEqual(rows[1]["start_ms"], rows[1]["end_ms"])
        self.assertEqual(rows[0]["spec_fingerprint"], sc.spec_fingerprint({"strategy": "keyframe"}))

    def test_unmatched_frame_path_raises(self):
        from runner.two_layer import link_frames_to_objects
        with self.assertRaises(KeyError):
            link_frames_to_objects([{"path": "/de/other.mp4", "frame_index": 0, "frame_time": 0.0}],
                                   self._OBJS)

    def test_missing_duration_raises(self):
        with self.assertRaises(KeyError):
            build_segment_rows([{"object_id": "x", "modality": "video"}], {"strategy": "whole"})

    def test_duration_unit_ms_vs_s_consistent(self):
        # 单位统一：duration_ms=2000 与 duration_s=2.0 必须产出相同切分（防 s 当 ms 用）
        spec = {"strategy": "fixed_interval_ms", "interval_ms": 1000}
        by_ms = build_segment_rows([{"object_id": "a", "duration_ms": 2000}], spec)
        by_s = build_segment_rows([{"object_id": "a", "duration_s": 2.0}], spec)
        self.assertEqual(len(by_ms), len(by_s), 2)
        self.assertEqual([(r["start_ms"], r["end_ms"]) for r in by_ms],
                         [(r["start_ms"], r["end_ms"]) for r in by_s])
        # 与 contract 的 plan 指纹口径一致（都统一到 ms）
        self.assertEqual(
            sc.segment_plan_fingerprint([{"object_id": "a", "duration_s": 2.0}], spec),
            sc.segment_plan_fingerprint([{"object_id": "a", "duration_ms": 2000}], spec))


@unittest.skipUnless(__import__("importlib.util", fromlist=["find_spec"]).find_spec("lance"),
                     "lance not installed")
class MaterializeEmptyTest(unittest.TestCase):
    def test_empty_segments_writes_schema_table(self):
        # 派生为空也写带 schema 的空表：下游读到 0 行而非表不存在
        import tempfile
        import pytest
        pytest.importorskip("daft")  # IO 边界：无 daft 时跳过
        import lance
        from runner.two_layer import materialize_segments_lance, SEGMENT_FIELDS
        with tempfile.TemporaryDirectory() as d:
            uri = f"{d}/empty_segments.lance"
            # whole 对空对象集 → 0 派生行
            rows = materialize_segments_lance([], {"strategy": "whole"}, uri)
            self.assertEqual(rows, [])
            t = lance.dataset(uri).to_table()
            self.assertEqual(t.num_rows, 0)
            for f in ("parent_id", "segment_index", "start_ms", "end_ms", "spec_fingerprint"):
                self.assertIn(f, t.schema.names)


if __name__ == "__main__":
    unittest.main()
