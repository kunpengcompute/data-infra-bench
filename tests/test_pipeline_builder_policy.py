import tempfile
import unittest
from importlib.util import find_spec


if find_spec("daft") is not None:
    from runner.pipeline_builder import _write_lance_in_elapsed, _cast_embedding_for_lance
else:
    _write_lance_in_elapsed = None
    _cast_embedding_for_lance = None


@unittest.skipIf(_write_lance_in_elapsed is None, "daft is not installed")
class PipelineBuilderPolicyTest(unittest.TestCase):
    def test_fair_profiles_skip_write_lance_by_default(self):
        self.assertFalse(_write_lance_in_elapsed({"perf_lock_profile": "fair_e2e"}))
        self.assertFalse(_write_lance_in_elapsed({"perf_lock_profile": "scale"}))

    def test_non_fair_profiles_keep_write_lance_by_default(self):
        self.assertTrue(_write_lance_in_elapsed({"perf_lock_profile": "smoke"}))
        self.assertTrue(_write_lance_in_elapsed({}))

    def test_explicit_write_lance_override_wins(self):
        self.assertTrue(
            _write_lance_in_elapsed(
                {"perf_lock_profile": "fair_e2e", "include_write_lance_in_elapsed": True}
            )
        )
        self.assertFalse(_write_lance_in_elapsed({"include_write_lance_in_elapsed": False}))


@unittest.skipIf(_cast_embedding_for_lance is None or find_spec("lance") is None,
                 "daft/lance not installed")
class A1VectorInLanceTest(unittest.TestCase):
    """A1：embedding sink 声明 vector_dim → Lance 存成 ANN-ready fixed_size_list（本机 smoke）。"""

    def _write(self, df, field, vector_dim):
        import daft, lance
        import pyarrow as pa
        df = _cast_embedding_for_lance(df, field, vector_dim)
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/v.lance"
            df.write_lance(p, mode="overwrite")
            return lance.dataset(p).to_table().column(field).type, pa

    def test_vector_dim_makes_fixed_size_list(self):
        import daft
        df = daft.from_pylist([{"embedding": [float(i), i + 0.5, i * 2.0]} for i in range(4)])
        typ, pa = self._write(df, "embedding", 3)
        self.assertTrue(pa.types.is_fixed_size_list(typ))
        self.assertEqual(typ.list_size, 3)

    def test_no_vector_dim_leaves_plain_list(self):
        import daft
        df = daft.from_pylist([{"embedding": [1.0, 2.0, 3.0]}])
        typ, pa = self._write(df, "embedding", None)
        self.assertFalse(pa.types.is_fixed_size_list(typ))  # 非向量 sink 不误 cast

    def test_emit_vector_mapper_to_fixed_size_list(self):
        # This is a UDF/sink schema test, not a model-quality integration test.
        from unittest.mock import patch
        import daft, lance
        import pyarrow as pa
        from runner.pipeline_builder import _apply_single_step
        from ops.vectorize_ops import VECTOR_EMIT_OPS, DEFAULT_BGE_DIM

        class SchemaModel:
            def encode(self, text, **kwargs):
                return [0.25] * DEFAULT_BGE_DIM

        self.assertIn("bge_vectorize_mapper", VECTOR_EMIT_OPS)
        df = daft.from_pydict({"text": ["hello world", "foo", ""]})
        step = {"dj_ops": "bge_vectorize_mapper", "category": "mapper",
                "params": {"dim": DEFAULT_BGE_DIM, "emit_vector": True}}
        with patch("ops.vectorize_ops._load_model", return_value=SchemaModel()) as loader:
            out_df, field = _apply_single_step(df, "text", step, seq=2)
            self.assertEqual(str(out_df.schema()[field].dtype), "List[Float32]")
            out_df = _cast_embedding_for_lance(out_df, field, DEFAULT_BGE_DIM)
            with tempfile.TemporaryDirectory() as d:
                p = f"{d}/v.lance"
                out_df.select(field).write_lance(p, mode="overwrite")
                column = lance.dataset(p).to_table().column(field)
                self.assertTrue(pa.types.is_fixed_size_list(column.type))
                self.assertEqual(column.type.list_size, DEFAULT_BGE_DIM)
                self.assertEqual(column.to_pylist(), [[0.25] * DEFAULT_BGE_DIM] * 2 + [[0.0] * DEFAULT_BGE_DIM])
            self.assertEqual(loader.call_count, 2)

    def test_missing_model_is_not_replaced_with_synthetic_vectors(self):
        from unittest.mock import patch
        from ops.vectorize_ops import dj_bge_vectorize_vec

        with patch("ops.vectorize_ops._load_model", side_effect=FileNotFoundError("offline model missing")):
            with self.assertRaisesRegex(FileNotFoundError, "offline model missing"):
                dj_bge_vectorize_vec("nonempty input")


@unittest.skipIf(_cast_embedding_for_lance is None, "daft is not installed")
class B1NativeTextEquivalenceTest(unittest.TestCase):
    """B1：文本 stand-in 退场到 Daft 原生前，逐算子证明 native 正则输出 == UDF stand-in 输出。

    锁住等价性：若 text_ops UDF 或 native 正则任一改动导致分歧，此测试失败（防退场悄悄改结果）。
    """

    _SAMPLES = [
        "Hi <b>x</b>  see http://a.co and www.b.io mail p+q@z.co.uk end",
        "<p>L</p>\n\n\ttabs   sp  Copyright 2020 Acme Inc. All rights reserved.",
        "© 2022 Baz. All Rights Reserved. tail",
        "plain text no markup",
    ]

    def test_native_regex_mappers_match_udf(self):
        import daft
        from ops.text_ops import MAPPER_REGISTRY
        from runner.pipeline_builder import _NATIVE_REGEX_MAPPERS, _native_regex_replace_expr

        for op, (pat, repl) in _NATIVE_REGEX_MAPPERS.items():
            udf = MAPPER_REGISTRY.get(op)
            self.assertIsNotNone(udf, f"{op} 无 UDF 对照")
            udf_out = [udf(s) for s in self._SAMPLES]
            df = daft.from_pydict({"t": self._SAMPLES}).with_column(
                "o", _native_regex_replace_expr("t", pat, repl))
            nat_out = [r["o"] for r in df.select("o").to_pylist()]
            self.assertEqual(udf_out, nat_out, f"{op}: native != UDF")

    def test_native_punctuation_mapper_matches_udf(self):
        import daft
        from ops.text_ops import MAPPER_REGISTRY
        from runner.pipeline_builder import _apply_native_char_map_mapper
        samples = ["“smart” ‘quotes’ en–dash em—dash", "plain - \" ' text", "混合“中”文’test–"]
        udf = MAPPER_REGISTRY["punctuation_normalization_mapper"]
        udf_out = [udf(s) for s in samples]
        df = daft.from_pydict({"t": samples})
        out, f = _apply_native_char_map_mapper(df, "t", "punctuation_normalization_mapper")
        nat_out = [r[f] for r in out.select(f).to_pylist()]
        self.assertEqual(udf_out, nat_out)

    def test_native_words_num_filter_matches_udf(self):
        import daft
        from ops.text_ops import make_words_num_filter
        from runner.pipeline_builder import _apply_native_words_num_filter

        samples = ["a b c", "one  two   three four", "  lead trail  ", "single",
                   "x " * 12, "", "中文 词 test 3", "tab\tsep\nnl"]
        udf = make_words_num_filter(min_num=3, max_num=10)
        udf_survivors = [s for s in samples if udf(s)]
        df = daft.from_pydict({"t": samples})
        out = _apply_native_words_num_filter(df, "t", {"min_num": 3, "max_num": 10})
        nat_survivors = [r["t"] for r in out.select("t").to_pylist()]
        self.assertEqual(udf_survivors, nat_survivors)


@unittest.skipIf(
    _cast_embedding_for_lance is None or find_spec("cv2") is None or find_spec("PIL") is None,
    "daft/cv2/PIL not installed")
class B2NativeImageEquivalenceTest(unittest.TestCase):
    """B2：Daft 原生 image 宽高/宽高比 filter == cv2 stand-in（真图本机 smoke）。"""

    _DIMS = [(200, 100), (50, 50), (1000, 20), (300, 400)]

    def _make_images(self, d):
        from PIL import Image
        paths = []
        for i, (w, h) in enumerate(self._DIMS):
            p = f"{d}/img{i}.png"
            Image.new("RGB", (w, h), (i * 40, i * 40, i * 40)).save(p)
            paths.append(p)
        return paths

    def test_native_shape_filter_matches_standin(self):
        import daft
        from ops.image_ops import dj_image_shape_ok
        from runner.pipeline_builder import _apply_native_image_shape_filter
        with tempfile.TemporaryDirectory() as d:
            paths = self._make_images(d)
            params = {"min_width": 100, "max_width": 999, "min_height": 30, "max_height": 1000}
            si = [p for p in paths if dj_image_shape_ok(p, **params)]
            out = _apply_native_image_shape_filter(daft.from_pydict({"p": paths}), "p", params)
            nat = [r["p"] for r in out.select("p").to_pylist()]
            self.assertEqual(si, nat)

    def test_native_aspect_filter_matches_standin(self):
        import daft
        from ops.image_ops import dj_image_aspect_ratio_ok
        from runner.pipeline_builder import _apply_native_image_aspect_filter
        with tempfile.TemporaryDirectory() as d:
            paths = self._make_images(d)
            params = {"min_ratio": 0.5, "max_ratio": 5.0}
            si = [p for p in paths if dj_image_aspect_ratio_ok(p, **params)]
            out = _apply_native_image_aspect_filter(daft.from_pydict({"p": paths}), "p", params)
            nat = [r["p"] for r in out.select("p").to_pylist()]
            self.assertEqual(si, nat)

    def _blob_df(self, paths):
        import daft
        rows = [{"p": p, "image_bytes": open(p, "rb").read(),
                 "bytes": __import__("os").path.getsize(p)} for p in paths]
        return daft.from_pylist(rows)

    def test_native_shape_filter_from_blob_column(self):
        # C1：blob=True 直接 decode Lance bytes 列（不 download），结果同 path 路径
        from ops.image_ops import dj_image_shape_ok
        from runner.pipeline_builder import _apply_native_image_shape_filter
        with tempfile.TemporaryDirectory() as d:
            paths = self._make_images(d)
            params = {"min_width": 100, "max_width": 999, "min_height": 30, "max_height": 1000}
            si = [p for p in paths if dj_image_shape_ok(p, **params)]
            out = _apply_native_image_shape_filter(self._blob_df(paths), "image_bytes", params, blob=True)
            nat = [r["p"] for r in out.select("p").to_pylist()]
            self.assertEqual(si, nat)

    def test_native_size_filter_from_bytes_column(self):
        # C1：size filter 用 bytes 元数据列（不 decode），== dj_image_size_ok(os.path.getsize)
        import os
        from ops.image_ops import dj_image_size_ok
        from runner.pipeline_builder import _apply_native_image_size_filter
        with tempfile.TemporaryDirectory() as d:
            paths = self._make_images(d)
            params = {"min_size": 140, "max_size": 100_000}
            si = [p for p in paths if dj_image_size_ok(p, **params)]
            out = _apply_native_image_size_filter(self._blob_df(paths), params)
            nat = [r["p"] for r in out.select("p").to_pylist()]
            self.assertEqual(si, nat)


def _av_usable() -> bool:
    """av 可用 = 能 import 且有 open()。存在能 import 但缺 av.open 的坏包，
    仅 find_spec 判不出来（会让测试 FAIL 而非 SKIP），故显式探 open 属性。"""
    if find_spec("av") is None:
        return False
    try:
        import av
        return hasattr(av, "open")
    except Exception:
        return False


@unittest.skipIf(_cast_embedding_for_lance is None or not _av_usable(),
                 "daft/av not installed or av lacks open() (broken package)")
class B4NativeVideoFramesTest(unittest.TestCase):
    """B4：video_extract_frames_mapper 退场到 Daft 原生 read_video_frames（本机 smoke，PyAV 合成视频）。

    锁两条本机才抓得到的解码器事实：
      (1) 读全帧 + filter is_key_frame 的关键帧计数 == 已知 gop 结构（可与 DJ/ffmpeg 精确比）；
      (2) `is_key_frame=True` 快路 buggy（丢末关键帧）→ 必须避开，本测试作为回归哨。
    """

    _N, _G, _W, _H = 60, 10, 64, 48  # 60 帧、gop=10 → 6 关键帧

    def _synth_video(self, d):
        import av, numpy as np, os
        path = os.path.join(d, "syn.mp4")
        c = av.open(path, mode="w")
        st = c.add_stream("libx264", rate=30)
        st.width, st.height, st.pix_fmt = self._W, self._H, "yuv420p"
        st.codec_context.gop_size = self._G
        st.codec_context.options = {"g": str(self._G), "keyint_min": str(self._G), "sc_threshold": "0"}
        for i in range(self._N):
            arr = np.full((self._H, self._W, 3), (i * 3) % 256, dtype=np.uint8)
            for pkt in st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
        c.close()
        return path

    def test_native_keyframes_match_gop_and_semantic_count(self):
        import daft
        from runner.pipeline_builder import _apply_native_video_extract_frames
        from runner.segmentation_contract import compare_derived_semantic
        expected_kf = self._N // self._G
        with tempfile.TemporaryDirectory() as d:
            path = self._synth_video(d)
            df = daft.from_pydict({"path": [path]})
            frames, field = _apply_native_video_extract_frames(
                df, "path",
                {"frame_sampling_method": "all_keyframes", "image_height": self._H, "image_width": self._W},
            )
            self.assertEqual(field, "data")  # 帧图像列，供下游帧级 filter/vectorize
            nat_kf = len(frames.to_pylist())
            self.assertEqual(nat_kf, expected_kf, "读全帧+filter 关键帧计数应等于 gop 结构")
            # 对象锚 + 帧计数语义比对（Q7 硬锁3），非帧字节
            errs = compare_derived_semantic(
                [{"object_id": path, "n": nat_kf}], [{"object_id": path, "n": expected_kf}],
                key="n", kind="count", id_key="object_id")
            self.assertEqual(errs, [])

    def test_is_key_frame_fast_path_is_buggy_regression_guard(self):
        # 回归哨：daft 0.7.2 的 is_key_frame=True 快路丢末关键帧 → 计数 < 读全帧+filter。
        # 若某天 daft 修了此 bug，此断言会失败，提示可切回快路（更省解码）。
        import daft
        with tempfile.TemporaryDirectory() as d:
            path = self._synth_video(d)
            filtered = daft.read_video_frames(path, image_height=self._H, image_width=self._W)
            filtered_kf = sum(1 for r in filtered.to_pylist() if r["is_key_frame"])
            fastpath_kf = len(
                daft.read_video_frames(path, image_height=self._H, image_width=self._W,
                                       is_key_frame=True).to_pylist())
            self.assertEqual(filtered_kf, self._N // self._G)
            self.assertLess(fastpath_kf, filtered_kf, "快路仍 buggy（预期丢帧）；若相等说明 daft 已修复")


@unittest.skipIf(_cast_embedding_for_lance is None or find_spec("PIL") is None,
                 "daft/PIL not installed")
class DNativeDownloadTest(unittest.TestCase):
    """D：download_file_mapper 退场到 Daft 原生 col.download()（本机 smoke）。"""

    def _imgs(self, d):
        from PIL import Image
        dims = [(200, 100), (50, 50), (1000, 20)]
        paths = []
        for i, (w, h) in enumerate(dims):
            p = f"{d}/i{i}.png"
            Image.new("RGB", (w, h), (i * 40,) * 3).save(p)
            paths.append(p)
        return paths

    def test_native_download_bytes_equal_file_bytes(self):
        import daft
        from runner.pipeline_builder import _apply_native_download, _field_is_binary
        with tempfile.TemporaryDirectory() as d:
            paths = self._imgs(d)
            df, field = _apply_native_download(daft.from_pydict({"p": paths}), "p")
            self.assertTrue(_field_is_binary(df, field))  # 产 Binary 列 → 下游自动 blob
            rows = df.select(field).to_pylist()
            for p, r in zip(paths, rows):
                self.assertEqual(r[field], open(p, "rb").read())

    def test_download_then_native_shape_autoblob_matches_standin(self):
        import daft
        from ops.image_ops import dj_image_shape_ok
        from runner.pipeline_builder import (_apply_native_download, _field_is_binary,
                                             _apply_native_image_shape_filter)
        with tempfile.TemporaryDirectory() as d:
            paths = self._imgs(d)
            params = {"min_width": 100, "max_width": 999, "min_height": 30, "max_height": 1000}
            si = [p for p in paths if dj_image_shape_ok(p, **params)]
            df, field = _apply_native_download(daft.from_pydict({"p": paths}), "p")
            out = _apply_native_image_shape_filter(df, field, params, blob=_field_is_binary(df, field))
            nat = [r["p"] for r in out.select("p").to_pylist()]
            self.assertEqual(si, nat)  # download→自动blob→shape == cv2 stand-in


if __name__ == "__main__":
    unittest.main()
