"""声明 = 执行：正式七条的 task 声明都能落到注册表实现，执行记录能发现声明与执行不一致。"""
import json
from pathlib import Path

import pytest

import registry
from runner import primary_launch as P
from runner.op_ledger import OperatorDeclarationError, OperatorLedger, builder_report, write_operator_receipt

ROOT = Path(__file__).resolve().parents[1]
# 外部扩展：媒体引擎的 media-reference 导入脚本不随本发行版提供，使用者接入引擎时自备；
# 其余登记为脚本的实现必须在仓库内存在。
EXTERNAL_SCRIPT_OPS = {("ad_video_media_reference_import", "ad_stage")}


def _primary_declarations():
    rows = json.loads((ROOT / "configs/pipelines/primary_review.json").read_text())["pipelines"]
    for row in rows:
        task = json.loads((ROOT / row["task"]).read_text())
        pipeline = (task.get("active_launch") or {}).get("pipeline") or task.get("pipeline")
        yield row["id"], task, pipeline


@pytest.mark.parametrize("kind,task,pipeline", list(_primary_declarations()), ids=lambda v: v if isinstance(v, str) else "")
def test_every_formal_declaration_is_registered_with_business_metadata(kind, task, pipeline):
    assert pipeline, f"{kind}: 正式任务必须声明算子链"
    registry.assert_pipeline_supported(pipeline)
    from runner.op_source_policy import source_for
    for step in pipeline:
        meta = registry.OPERATOR_CATALOG[registry.step_dj_ops(step)]
        assert meta.business_stage and meta.micro_ops, meta.dj_ops
        source_for(meta.dj_ops)   # 实现来源策略表同样登记


def test_every_registered_implementation_loads():
    for (dj_ops, contract), ref in registry.OP_IMPLS.items():
        impl, origin = registry.resolve_impl(dj_ops, contract)
        assert origin["impl"] == ref.target
        if ref.kind == "callable":
            assert callable(impl)
        elif ref.kind == "script":
            assert (ROOT / impl).is_file() or (dj_ops, contract) in EXTERNAL_SCRIPT_OPS, impl


def test_vector_worker_ops_match_worker_cli():
    import runner.vector_bench_run as V
    import inspect
    src = inspect.getsource(V.worker_main)
    for name in ("lance_vector_index_build", "lance_vector_search"):
        op, _ = registry.resolve_impl(name, "vector_worker")
        assert f'"{op}"' in src


def test_impl_ref_replaces_only_callable_bindings():
    step = {"dj_ops": "pdf_parse_mapper", "impl_ref": "runner.two_layer_pdf:_extract_text_layer_blocks"}
    _, origin = registry.resolve_impl("pdf_parse_mapper", "pdf_page", step)
    assert origin["variant"] == "task_impl_ref"
    with pytest.raises(ValueError, match="不能用 impl_ref"):
        registry.resolve_impl("lance_vector_search", "vector_worker", {"impl_ref": "x:y"})
    with pytest.raises(KeyError, match="契约"):
        registry.resolve_impl("pdf_parse_mapper", "video_fanout")


def test_ledger_flags_unbound_order_and_undeclared():
    pipeline = [{"dj_ops": "pdf_parse_mapper"}, {"dj_ops": "pdf_ocr_mapper"}, {"dj_ops": "write_lance"}]
    ledger = OperatorLedger(pipeline, runner="t")
    ledger.resolve("pdf_ocr_mapper", "pdf_page")
    ledger.resolve("pdf_parse_mapper", "pdf_page")          # 绑定顺序早于已绑定的后一步
    report = ledger.report()
    assert report["consistent"] is False
    assert report["order_violations"] and report["unbound"] == [{"index": 2, "dj_ops": "write_lance"}]
    with pytest.raises(OperatorDeclarationError, match="未声明"):
        ledger.resolve("pdf_table_extract_mapper", "pdf_page")


def test_ledger_routes_optional_and_waived_steps():
    pipeline = [{"dj_ops": "write_lance", "route": "e"}, {"dj_ops": "write_lance", "route": "fb", "optional": True},
                {"dj_ops": "write_lance", "route": "b1c"}]
    ledger = OperatorLedger(pipeline, runner="t")
    child = OperatorLedger(None, runner="child")
    child.resolve("write_lance", "ad_result_table")
    ledger.absorb(child.report(), route="e")
    assert ledger.report()["consistent"] is False            # b1c 未执行
    ledger.waive(lambda s: s.get("route") == "b1c", "pending")
    report = ledger.report()
    assert report["consistent"] is True and report["waived"][0]["reason"] == "pending"


def test_pdf_binding_follows_declaration():
    from runner.two_layer_pdf import DEFAULT_PDF_PIPELINE, bind_pdf_pipeline, chunk_blocks
    task = json.loads((ROOT / "tasks/pipeline_pdf_full_min_v1.json").read_text())
    ops, embedder, chunk_size, ledger = bind_pdf_pipeline(task["pipeline"], task_id=task["task_id"])
    report = ledger.report()
    assert report["consistent"] is True and chunk_size == 256 and ops.chunker is chunk_blocks
    assert embedder.keywords == {"dim": 384, "model_name": "all-MiniLM-L6-v2"}
    with pytest.raises(ValueError, match="不一致"):
        bind_pdf_pipeline(task["pipeline"], chunk_size=100)
    with pytest.raises(OperatorDeclarationError, match="不支持"):
        bind_pdf_pipeline(list(DEFAULT_PDF_PIPELINE) + [{"dj_ops": "clean_html_mapper"}])


def test_audio_segmentation_is_declared_in_v1_and_cli_spec_must_agree():
    from runner.two_layer_audio import bind_audio_pipeline
    task = json.loads((ROOT / "tasks/audio_asr_prep_canonical_v1.json").read_text())
    ledger, spec, object_steps, fanout = bind_audio_pipeline(task["pipeline"], task_id=task["task_id"])
    assert ledger.report()["consistent"] is True
    assert spec == {"strategy": "fixed_interval_ms", "interval_ms": 1000} and len(object_steps) == 6
    assert fanout.__name__ == "daft_audio_fanout"
    with pytest.raises(ValueError, match="不一致"):
        bind_audio_pipeline(task["pipeline"], cli_spec={"strategy": "fixed_interval_ms", "interval_ms": 500})
    old = {"pipeline": [step for step in task["pipeline"] if step["dj_ops"] != "audio_segment_mapper"]}
    report = bind_audio_pipeline(old["pipeline"])[0].report()
    assert report["consistent"] is False and report["implicit"][0]["dj_ops"] == "audio_segment_mapper"


def test_video_v1_declares_duration_filter_where_it_runs():
    from runner.two_layer_video_segments import bind_video_pipeline, partition_video_segment_pipeline
    for name, consistent in (("video_scene_split_etl_v1", True), ("video_scene_split_etl", False)):
        pipeline = json.loads((ROOT / "tasks/video_scene_split_etl_v1.json").read_text())["pipeline"]
        if not consistent:
            pipeline[2], pipeline[3] = pipeline[3], pipeline[2]
        stages = partition_video_segment_pipeline(pipeline)
        ledger, scene, duration, frame = bind_video_pipeline(pipeline, stages)
        report = ledger.report()
        assert report["consistent"] is consistent, report
        assert scene.keyword == "threshold" and duration.keyword == "segment_time"
        if not consistent:   # v0 把时长过滤写在场景切分后，执行器在对象层先跑它
            assert report["order_violations"][0]["bound"] == "video_split_by_scene_mapper"


def test_builder_report_counts_sink_only_when_written():
    pipeline = [{"dj_ops": "clean_html_mapper"}, {"dj_ops": "write_lance"}]
    executed = [{"dj_ops": "clean_html_mapper", "implementation": "python_udf"}]
    assert builder_report(pipeline, executed, sink_written=True, task_id=None)["consistent"] is True
    assert builder_report(pipeline, executed, sink_written=False, task_id=None)["consistent"] is False


def test_primary_launch_requires_consistent_operator_receipts(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="missing"):
        P.verify_operator_receipts("pdf", tmp_path)
    monkeypatch.setenv("VOLC_PRIMARY_EXECUTION", json.dumps({"receipt_dir": str(tmp_path / "runtime_receipts")}))
    ledger = OperatorLedger([{"dj_ops": "pdf_parse_mapper"}], runner="t")
    write_operator_receipt(ledger.report(), "pdf")
    with pytest.raises(RuntimeError, match="differ"):
        P.verify_operator_receipts("pdf", tmp_path)
    ledger.resolve("pdf_parse_mapper", "pdf_page")
    write_operator_receipt(ledger.report(), "pdf")            # 同一进程覆盖
    assert P.verify_operator_receipts("pdf", tmp_path)["ok"]
