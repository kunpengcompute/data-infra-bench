import unittest

from ops.audio_ops import _ffmpeg_audio_filter_expr
from ops.video_ops import _ffmpeg_video_filter_expr


class AudioFFmpegWrappedMapperTest(unittest.TestCase):
    def test_dj_filter_kwargs_are_rendered_as_ffmpeg_filter_options(self):
        self.assertEqual(
            _ffmpeg_audio_filter_expr("atrim", {"end": 1.0}),
            "atrim=end=1.0",
        )

    def test_legacy_raw_af_form_is_still_supported(self):
        self.assertEqual(
            _ffmpeg_audio_filter_expr("atempo", {"af": "atempo=1.5"}),
            "atempo=1.5",
        )

    def test_empty_kwargs_leave_filter_name_unchanged(self):
        self.assertEqual(_ffmpeg_audio_filter_expr("loudnorm", None), "loudnorm")


class VideoFFmpegWrappedMapperTest(unittest.TestCase):
    def test_dj_filter_kwargs_are_rendered_as_ffmpeg_video_filter_options(self):
        self.assertEqual(
            _ffmpeg_video_filter_expr("scale", {"w": 320, "h": 240}),
            "scale=w=320:h=240",
        )


if __name__ == "__main__":
    unittest.main()
