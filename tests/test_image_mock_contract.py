"""IMG-01 的 GPU Mock 合同（Mock 规范 §三.2）与 CPU 步骤保持真实实现。

锁住：Mock 输入 ID 与机器数据根无关；不同 Mock 算子分数互相独立；运行标识按步骤参数如实记录是否符合
输出合同；CPU 的 download_file_mapper 不记为占位；七条统一入口都写 Mock 标识；清单样本键可带到产物。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ops import mock_provenance as mp

REPO = Path(__file__).resolve().parents[1]


def _with_root(monkeypatch, root: Path) -> None:
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(root))


def test_mock_input_id_is_independent_of_data_root(tmp_path, monkeypatch):
    a, b = tmp_path / "machine_a" / "de_bench", tmp_path / "machine_b" / "bench_root"
    a.mkdir(parents=True), b.mkdir(parents=True)
    rel = "fixtures/media/images/img_000000.jpg"
    _with_root(monkeypatch, a)
    id_a = mp.mock_input_id(str(a / rel))
    vec_a = mp.mock_vector(id_a, 8)
    _with_root(monkeypatch, b)
    id_b = mp.mock_input_id(str(b / rel))
    assert id_a == id_b == rel
    assert mp.mock_vector(id_b, 8) == vec_a
    # 不在数据根下的路径、URI、相对路径原样保留
    assert mp.mock_input_id("/elsewhere/x.jpg") == "/elsewhere/x.jpg"
    assert mp.mock_input_id("https://h/x.jpg") == "https://h/x.jpg"
    assert mp.mock_input_id(rel) == rel


def test_mock_input_id_for_bytes_is_content_hash():
    assert mp.mock_input_id(b"abc") == mp.mock_input_id(bytearray(b"abc"))
    assert mp.mock_input_id(b"abc").startswith("sha256:")
    assert mp.mock_input_id(b"abc") != mp.mock_input_id(b"abd")


def test_wired_image_filters_use_root_relative_id_and_independent_scores(tmp_path, monkeypatch):
    from ops.spec_stub_ops import dj_image_aesthetics_ok, dj_image_text_similarity_ok
    _with_root(monkeypatch, tmp_path)
    paths = [str(tmp_path / f"img_{i:06d}.jpg") for i in range(200)]
    aes = [mp.mock_score(mp.mock_input_id(p), "image_aesthetics_filter") for p in paths]
    sim = [mp.mock_score(mp.mock_input_id(p), "image_text_similarity_filter") for p in paths]
    assert aes != sim                                   # 两个模型的分数不再完全相同
    for p, s in zip(paths, aes):
        assert dj_image_aesthetics_ok(p, min_score=0.5) is (s >= 0.5)
    for p, s in zip(paths, sim):
        assert dj_image_text_similarity_ok(p, min_score=0.5) is (s >= 0.5)


def test_clip_vector_fn_keys_by_root_relative_id(tmp_path, monkeypatch):
    from ops.vectorize_ops import resolve_vector_fn
    _with_root(monkeypatch, tmp_path)
    fn = resolve_vector_fn("image_clip_vectorize_mapper", {"dim": 512, "emit_vector": True})
    v = fn(str(tmp_path / "a" / "x.jpg"))
    assert len(v) == 512 and v == mp.mock_vector("a/x.jpg", 512)


def test_manifest_reports_contract_from_step_params():
    v0 = json.loads((REPO / "tasks/pipeline_image_full_min.json").read_text())["pipeline"]
    v1 = json.loads((REPO / "tasks/pipeline_image_full_min_v1.json").read_text())["pipeline"]
    m0, m1 = mp.mock_manifest(v0), mp.mock_manifest(v1)
    clip0 = next(o for o in m0["ops"] if o["dj_ops"] == "image_clip_vectorize_mapper")
    clip1 = next(o for o in m1["ops"] if o["dj_ops"] == "image_clip_vectorize_mapper")
    assert clip0["contract_ok"] is False and m0["contract_ok"] is False    # v0 字符串占位如实记为不符
    assert clip1["contract_ok"] is True and clip1["emitted_output"] == "fixed_size_list<float>[512]"
    assert m1["contract_ok"] is True and m1["seed_rule"] == mp.SEED_RULE
    assert {o["dj_ops"] for o in m1["ops"]} == {
        "image_aesthetics_filter", "image_text_similarity_filter", "image_clip_vectorize_mapper"}


def test_v1_changes_only_gpu_mock_steps_and_output_keys():
    v0 = json.loads((REPO / "tasks/pipeline_image_full_min.json").read_text())
    v1 = json.loads((REPO / "tasks/pipeline_image_full_min_v1.json").read_text())
    assert [s["dj_ops"] for s in v0["pipeline"]] == [s["dj_ops"] for s in v1["pipeline"]]
    for s0, s1 in zip(v0["pipeline"], v1["pipeline"]):
        if s0["dj_ops"] not in ("image_clip_vectorize_mapper", "write_lance"):
            assert s0 == s1                                  # CPU 步骤与另两个 Mock 不变
    assert v1["input"]["id_field"] == "sample_id"


def test_download_mapper_is_real_cpu_op_not_stub():
    from registry import resolve_mapper_fn
    from runner.pipeline_builder import callable_origin
    got = callable_origin(resolve_mapper_fn("download_file_mapper", None))
    assert got == {"impl": "ops.io_ops.dj_download_file", "is_stub": False}


def test_primary_launch_records_mock_provenance_for_all_seven():
    from runner.primary_launch import load_inventory, task_mock_provenance
    rows = {r["id"]: r for r in load_inventory()}
    assert len(rows) == 7
    for pid, row in rows.items():
        man = task_mock_provenance(row)
        assert man["source"] == row["task"]
        if pid == "image":
            assert man["has_mock"] is True and man["contract_ok"] is True
        else:
            assert man["has_mock"] is False and man["ops"] == []


def test_file_manifest_carries_declared_id_field(tmp_path, monkeypatch):
    from runner.input_loader import build_file_manifest_input
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    m = tmp_path / "m.jsonl"
    m.write_text("\n".join(json.dumps({"sample_id": f"s{i}", "file_path": f"img/{i}.jpg"}) for i in range(3)) + "\n")
    out = build_file_manifest_input({"kind": "file_manifest", "field": "file_path", "manifest_path": str(m),
                                     "id_field": "sample_id"})
    assert out["id_field"] == "sample_id" and out["id_data"] == ["s0", "s1", "s2"]
    plain = build_file_manifest_input({"kind": "file_manifest", "field": "file_path", "manifest_path": str(m)})
    assert plain["id_field"] is None and plain["id_data"] is None
    m.write_text(json.dumps({"file_path": "img/0.jpg"}) + "\n")
    with pytest.raises(ValueError, match="id_field"):
        build_file_manifest_input({"kind": "file_manifest", "field": "file_path", "manifest_path": str(m),
                                   "id_field": "sample_id"})
