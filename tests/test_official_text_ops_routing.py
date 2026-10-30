import unittest

from registry import resolve_filter_fn, resolve_mapper_fn


class OfficialTextOpsRoutingTest(unittest.TestCase):
    def test_sentence_split_can_route_to_official_adapter(self):
        fn = resolve_mapper_fn(
            "sentence_split_mapper",
            {"lang": "en"},
            use_official_text_ops=True,
        )
        self.assertEqual(fn.__module__, "registry")

    def test_whitespace_can_route_to_official_adapter(self):
        fn = resolve_mapper_fn(
            "whitespace_normalization_mapper",
            None,
            use_official_text_ops=True,
        )
        self.assertEqual(fn.__module__, "ops.datajuicer_official_text_ops")

    def test_language_id_can_route_to_official_adapter(self):
        fn = resolve_filter_fn(
            "language_id_score_filter",
            {"lang": "en", "min_score": 0.6},
            use_official_text_ops=True,
        )
        self.assertEqual(fn.__module__, "registry")


if __name__ == "__main__":
    unittest.main()
