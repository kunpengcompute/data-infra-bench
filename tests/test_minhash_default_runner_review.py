from unittest.mock import patch

import daft
import pytest

from runner.minhash_lsh import MinHashLSHParams, minhash_lsh_dedup


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_local_propagation_requires_explicit_opt_in(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("VOLC_DEDUP_NATIVE_PROPAGATION", raising=False)
    else:
        monkeypatch.setenv("VOLC_DEDUP_NATIVE_PROPAGATION", flag)
    from runner.minhash_lsh import propagate_min_labels
    df = daft.from_pydict({"id": [1, 2], "text": ["one two three four five", "one two three four five"]})
    with patch("runner.native_propagation.propagate_in_native_subprocess",
               side_effect=lambda b, l, c, **kw: propagate_min_labels(b, l, c, **kw)) as local:
        output, result = minhash_lsh_dedup(df, id_col="id", text_col="text", params=MinHashLSHParams())
        assert output.to_pydict()["id"] == [1]
    assert local.call_count == (1 if flag == "1" else 0)
    if flag != "1":
        assert result["propagation_backend"] == "current_runner"
