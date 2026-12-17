import copy
import json

import pytest

from scripts.pipelines.run_lance_vector_bench import CONFIG, build_gate_violations, opt_candidate_profile
from runner.vector_bench_run import plan_steps


def profile():
    cfg = json.loads(CONFIG.read_text())
    identity = {"repo": "https://example.invalid/optimized-lance", "commit": "a" * 40,
                "expected_version_prefix": "14.0.0", "features": ["IVF_RQ"]}
    task = {"machine_builds": {"devbox": ["V0", "V1", "V2"]}, "matrix": {"pca_dimensions": [256]}}
    return cfg, task, identity


def test_opt_is_independent_and_does_not_mutate_historical_profile():
    cfg, task, identity = profile()
    old_cfg, old_task = copy.deepcopy(cfg), copy.deepcopy(task)
    candidate, selected = opt_candidate_profile(cfg, task, identity)
    assert cfg == old_cfg and task == old_task
    assert set(candidate["builds"]) == {"V0", "OPT"}
    assert selected["matrix"]["pca_dimensions"] == []
    assert selected["machine_builds"]["devbox"] == ["V0", "OPT"]
    assert plan_steps(["V0", "OPT"], candidate["builds"], {"V0": "py0", "OPT": "pyopt"},
                      {"pca_dimension": None}) == [("V0", ["V0"]), ("OPT", ["OPT"])]


def test_opt_keeps_identity_hash_and_version_gates_without_requiring_sve():
    cfg, task, identity = profile()
    candidate, _ = opt_candidate_profile(cfg, task, identity)
    env = {"machine": "aarch64", "lance_version": "14.0.0b15", "supports_pca": False, "sve": None,
           "native_lib_sha256": "library-hash",
           "build_info": {"commit": identity["commit"], "repo": identity["repo"], "cherry_picks": [],
                          "installed_native_lib_sha256": "library-hash"}}
    assert build_gate_violations(candidate, "OPT", env, "aarch64") == []
    env["native_lib_sha256"] = "changed-library"
    assert build_gate_violations(candidate, "OPT", env, "aarch64")
    env["native_lib_sha256"] = "library-hash"
    env["build_info"]["repo"] = "different fork"
    assert any("候选身份" in s for s in build_gate_violations(candidate, "OPT", env, "aarch64"))


def test_opt_shared_index_is_explicit_and_v1_linkage_is_refused():
    cfg, task, identity = profile()
    identity["query_only_reuses"] = "V0"
    candidate, _ = opt_candidate_profile(cfg, task, identity)
    assert plan_steps(["V0", "OPT"], candidate["builds"], {"V0": "p0", "OPT": "p1"},
                      {"pca_dimension": None}) == [("V0", ["V0", "OPT"])]
    identity["query_only_reuses"] = "V1"
    with pytest.raises(ValueError, match="V1/V2"):
        opt_candidate_profile(cfg, task, identity)


@pytest.mark.parametrize("key,value", [("commit", "main"), ("features", ["PCA"]),
                                       ("repo", ""), ("cherry_pick", ["short"])])
def test_invalid_opt_identity_rejected(key, value):
    cfg, task, identity = profile()
    identity[key] = value
    with pytest.raises(ValueError):
        opt_candidate_profile(cfg, task, identity)
