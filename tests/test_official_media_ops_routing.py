import os
import unittest

from ops import datajuicer_official_media_ops as official_media_ops
from registry import resolve_filter_fn


class OfficialMediaOpsRoutingTest(unittest.TestCase):
    def test_image_shape_can_route_to_official_adapter(self):
        fn = resolve_filter_fn(
            "image_shape_filter",
            {"min_width": 64},
            use_official_media_ops=True,
        )
        self.assertEqual(fn.__module__, "registry")

    def test_image_size_can_route_to_official_adapter_without_params(self):
        fn = resolve_filter_fn(
            "image_size_filter",
            None,
            use_official_media_ops=True,
        )
        self.assertEqual(fn.__module__, "ops.datajuicer_official_media_ops")

    def test_uncovered_image_filter_falls_back_to_standin(self):
        fn = resolve_filter_fn(
            "image_face_count_filter",
            None,
            use_official_media_ops=True,
        )
        self.assertEqual(fn.__module__, "ops.image_ops")

    def test_official_media_op_exceptions_are_loud_by_default(self):
        original = official_media_ops._dj_file_size
        official_media_ops._dj_file_size = lambda _path: (_ for _ in ()).throw(
            ValueError("bad sample")
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "image_size_filter.*bad sample"):
                official_media_ops.dj_official_image_size_filter("/tmp/nope.jpg")
        finally:
            official_media_ops._dj_file_size = original

    def test_official_media_op_errors_can_be_dropped_explicitly(self):
        original = official_media_ops._dj_file_size
        official_media_ops._dj_file_size = lambda _path: (_ for _ in ()).throw(
            ValueError("bad sample")
        )
        os.environ["VOLC_OFFICIAL_MEDIA_DROP_ERRORS"] = "1"
        try:
            self.assertFalse(official_media_ops.dj_official_image_size_filter("/tmp/nope.jpg"))
        finally:
            os.environ.pop("VOLC_OFFICIAL_MEDIA_DROP_ERRORS", None)
            official_media_ops._dj_file_size = original

    def test_image_shape_uses_dimensions_and_closed_ranges(self):
        original = official_media_ops._dj_load_image_size
        official_media_ops._dj_load_image_size = lambda _path: (640, 480)
        try:
            self.assertTrue(
                official_media_ops.dj_official_image_shape_filter(
                    "/tmp/nope.jpg",
                    min_width=640,
                    max_width=640,
                    min_height=480,
                    max_height=480,
                )
            )
            self.assertFalse(
                official_media_ops.dj_official_image_shape_filter(
                    "/tmp/nope.jpg",
                    min_width=641,
                    max_width=1000,
                    min_height=1,
                    max_height=1000,
                )
            )
        finally:
            official_media_ops._dj_load_image_size = original

    def test_image_aspect_ratio_uses_width_div_height(self):
        original = official_media_ops._dj_load_image_size
        official_media_ops._dj_load_image_size = lambda _path: (640, 320)
        try:
            self.assertTrue(
                official_media_ops.dj_official_image_aspect_ratio_filter(
                    "/tmp/nope.jpg",
                    min_ratio=2.0,
                    max_ratio=2.0,
                )
            )
            self.assertFalse(
                official_media_ops.dj_official_image_aspect_ratio_filter(
                    "/tmp/nope.jpg",
                    min_ratio=2.1,
                    max_ratio=3.0,
                )
            )
        finally:
            official_media_ops._dj_load_image_size = original

    def test_image_size_uses_dj_size_parser(self):
        original_file_size = official_media_ops._dj_file_size
        original_size_to_bytes = official_media_ops._dj_size_to_bytes
        official_media_ops._dj_file_size = lambda _path: 2048
        official_media_ops._dj_size_to_bytes = lambda size: {"1KB": 1024, "2KB": 2048, "3KB": 3072}[size]
        try:
            self.assertTrue(
                official_media_ops.dj_official_image_size_filter(
                    "/tmp/nope.jpg",
                    min_size="2KB",
                    max_size="2KB",
                )
            )
            self.assertFalse(
                official_media_ops.dj_official_image_size_filter(
                    "/tmp/nope.jpg",
                    min_size="3KB",
                    max_size="3KB",
                )
            )
        finally:
            official_media_ops._dj_file_size = original_file_size
            official_media_ops._dj_size_to_bytes = original_size_to_bytes


if __name__ == "__main__":
    unittest.main()
