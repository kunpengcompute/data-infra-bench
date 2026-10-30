import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from runner import dj_native


class DjNativeModelCacheTest(unittest.TestCase):
    def test_existing_env_cache_wins(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td) / "models"
            cache.mkdir()
            (cache / "lid.176.bin").write_bytes(b"x")
            with mock.patch.dict(os.environ, {"DATA_JUICER_MODELS_CACHE": str(cache)}, clear=False):
                dj_native._ensure_dj_model_cache_env()
                self.assertEqual(os.environ["DATA_JUICER_MODELS_CACHE"], str(cache))

    def test_root_models_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "bench_root"
            cache = root / "models"
            cache.mkdir(parents=True)
            (cache / "lid.176.bin").write_bytes(b"x")
            with mock.patch("runner.dj_native.de_bench_root", return_value=root):
                with mock.patch.dict(os.environ, {}, clear=True):
                    dj_native._ensure_dj_model_cache_env()
                    self.assertEqual(os.environ["DATA_JUICER_MODELS_CACHE"], str(cache))


if __name__ == "__main__":
    unittest.main()
