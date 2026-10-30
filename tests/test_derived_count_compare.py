"""⑤ derived_count_compare 纯逻辑单测：plannable 强制 exact、keyframe 容差需显式声明、
按 parent_id 比对且 id 集合不一致算 fail。不依赖 daft/ffmpeg。
"""
from __future__ import annotations

import unittest

from runner.derived_count_compare import (
    KEYFRAME_TOLERANCE,
    compare_derived_counts,
    resolve_compare_tolerance,
)

_KEYFRAME = {"strategy": "keyframe"}
_PLANNABLE = {"strategy": "fixed_count", "count": 3}


class ProfileTest(unittest.TestCase):
    def test_keyframe_gets_tolerance_and_reason(self):
        tol, reason = resolve_compare_tolerance(_KEYFRAME)
        self.assertEqual(tol, KEYFRAME_TOLERANCE)
        self.assertTrue(reason and "keyframe" in reason.lower())

    def test_plannable_specs_forced_exact_no_reason(self):
        for spec in (_PLANNABLE, {"strategy": "uniform_fps", "fps": 2.0},
                     {"strategy": "fixed_interval_ms", "interval_ms": 500}, {"strategy": "whole"}):
            tol, reason = resolve_compare_tolerance(spec)
            self.assertEqual(tol, 0, spec)
            self.assertIsNone(reason, spec)


class PlannableTest(unittest.TestCase):
    def test_exact_pass(self):
        c = compare_derived_counts({"a": 3, "b": 3}, {"a": 3, "b": 3}, _PLANNABLE)
        self.assertEqual(c["count_compare_status"], "exact")
        self.assertEqual(c["exact_fail_count"], 0)
        self.assertFalse(c["id_set_mismatch"])

    def test_mismatch_fails(self):
        c = compare_derived_counts({"a": 3, "b": 2}, {"a": 3, "b": 3}, _PLANNABLE)
        self.assertEqual(c["count_compare_status"], "fail")
        self.assertEqual(c["exact_fail_count"], 1)

    def test_tolerance_on_plannable_loud_fails(self):
        with self.assertRaises(ValueError):
            compare_derived_counts({"a": 3}, {"a": 3}, _PLANNABLE, tolerance=1,
                                   tolerance_reason="x")

    def test_per_parent_fields(self):
        c = compare_derived_counts({"a": 3}, {"a": 2}, _PLANNABLE)
        row = c["per_parent"][0]
        self.assertEqual(set(row), {"parent_id", "daft_count", "dj_count", "diff",
                                    "pass_exact", "pass_tolerance"})
        self.assertEqual(row["diff"], 1)
        self.assertFalse(row["pass_exact"])


class KeyframeTest(unittest.TestCase):
    def test_exact_pass_is_default(self):
        c = compare_derived_counts({"a": 7, "b": 4}, {"a": 7, "b": 4}, _KEYFRAME)
        self.assertEqual(c["count_compare_status"], "exact")

    def test_off_by_one_without_tolerance_fails(self):
        c = compare_derived_counts({"a": 7}, {"a": 6}, _KEYFRAME)
        self.assertEqual(c["count_compare_status"], "fail")
        self.assertEqual(c["exact_fail_count"], 1)

    def test_off_by_one_with_declared_tolerance_passes_as_tolerance(self):
        c = compare_derived_counts({"a": 7, "b": 4}, {"a": 6, "b": 4}, _KEYFRAME,
                                   tolerance=1, tolerance_reason="PyAV vs ffmpeg GOP")
        self.assertEqual(c["count_compare_status"], "tolerance")
        self.assertEqual(c["exact_pass_count"], 1)          # b 精确
        self.assertEqual(c["exact_fail_count"], 1)          # 仍显示 exact 失败数
        self.assertEqual(c["tolerance_pass_count"], 2)      # 两者都在容差内
        # diff_samples 即便 tolerance 通过也要暴露 exact mismatch（设计要求）
        self.assertEqual(len(c["diff_samples"]), 1)
        self.assertEqual(c["diff_samples"][0]["parent_id"], "a")
        self.assertEqual(c["diff_samples"][0]["diff"], 1)

    def test_off_by_two_exceeds_tolerance_one_fails(self):
        c = compare_derived_counts({"a": 9}, {"a": 7}, _KEYFRAME,
                                   tolerance=1, tolerance_reason="r")
        self.assertEqual(c["count_compare_status"], "fail")

    def test_tolerance_without_reason_loud_fails(self):
        with self.assertRaises(ValueError):
            compare_derived_counts({"a": 7}, {"a": 6}, _KEYFRAME, tolerance=1)

    def test_negative_tolerance_loud_fails(self):
        with self.assertRaises(ValueError):
            compare_derived_counts({"a": 7}, {"a": 7}, _KEYFRAME, tolerance=-1)


class IdSetTest(unittest.TestCase):
    def test_id_set_mismatch_fails_even_if_overlap_exact(self):
        c = compare_derived_counts({"a": 3, "b": 3}, {"a": 3}, _PLANNABLE)
        self.assertTrue(c["id_set_mismatch"])
        self.assertEqual(c["count_compare_status"], "fail")

    def test_global_totals_equal_but_per_parent_mismatch_fails(self):
        # 全局总数相等(6==6)但单 parent 错配 → 必须 fail（不按全局总数比）。
        c = compare_derived_counts({"a": 4, "b": 2}, {"a": 2, "b": 4}, _PLANNABLE)
        self.assertEqual(c["daft_frames"], c["dj_frames"])
        self.assertEqual(c["count_compare_status"], "fail")


if __name__ == "__main__":
    unittest.main()
