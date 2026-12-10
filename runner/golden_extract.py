"""Golden full-mode result extractor（升级：配置闸→产物闸）。

把一条 core pipeline 的**真实 run 产物**（run manifest + 物理 Lance 表）提取成
`check_golden` 消费的 observed dict。职责分离：

- `check_golden`（golden_acceptance.py）纯逻辑判定，不碰 IO。
- 本模块负责**回读真实 Lance**：schema/rows/向量 fixed_size_list 维度/两层 parent_id 链路，
  与 run manifest 里的 run 级事实（kept/dropped/fingerprint）合并成 observed。

设计红线（设计口径）：
- 不硬编码任何机器绝对路径：路径由 run manifest 提供，相对路径按 VOLC_DE_BENCH_ROOT / repo 解析。
- 不因产物缺失 silent pass：Lance 打不开 → lance_readable=False；缺 parent-link 证据 → 该链路判 False。
- Lance 读取通过 `lance_reader` 注入（**调用时解析**，非 def-time 默认），单测可注入假 reader；
  默认 reader 用 `lance`+`pyarrow`（无需 daft）。

run manifest（--result-json 里每条 pipeline 一份）字段：
  status(str)                     : 该次 run 状态
  lance_outputs({名: 路径})        : 物理 Lance 产物（主输出 + 派生表）；相对路径按 root 解析
  primary_output(str)             : lance_outputs 中主输出名（取 columns/rows/vector）；单产物时可省
  filter_kept / filter_dropped    : run 级过滤计数（透传）
  fingerprints({名: 值})           : run 算出的指纹（present 且非空视为一致）
  fingerprints_consistent({名:bool}): 显式一致性（有则覆盖 present 推断，供跨 run 比对）
  parent_links([{name,child,child_key,parent,parent_key}]): 两层表 parent_id 链路证据；
                                    child/parent 引用 lance_outputs 的名字
  columns / output_rows / vector_columns : 无 Lance 可回读时的透传兜底（如 AD/PDF 首版）

产出 observed 见 golden_acceptance.check_golden 的 result 字段说明。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parents[1]


class LanceView:
    """默认 reader 返回的最小 Lance 视图（rows + pyarrow schema + 取列值）。"""

    def __init__(self, dataset: Any):
        self._ds = dataset

    def count_rows(self) -> int:
        return int(self._ds.count_rows())

    def schema(self) -> Any:
        return self._ds.schema

    def column_values(self, name: str) -> list[Any]:
        return self._ds.to_table(columns=[name]).column(name).to_pylist()


def _default_lance_reader(path: Path, version: int | None = None) -> LanceView:
    import lance

    return LanceView(lance.dataset(str(path), version=version))


def _resolve_path(path: str, root: str | None) -> Path | None:
    """相对路径按 root → cwd → repo 解析；不硬编码绝对路径。找不到返回 None（不 silent pass）。"""
    p = Path(path)
    if p.is_absolute():
        return p if p.exists() else None
    cands: list[Path] = []
    if root:
        cands.append(Path(root) / p)
    cands.append(Path.cwd() / p)
    cands.append(_REPO_ROOT / p)
    for c in cands:
        if c.exists():
            return c
    return None


def _vector_info_from_field(field: Any) -> dict[str, Any] | None:
    """pyarrow field → {dim, is_fixed_size_list}；非 list 类型返回 None。"""
    import pyarrow as pa

    t = field.type
    if pa.types.is_fixed_size_list(t):
        return {"dim": int(t.list_size), "is_fixed_size_list": True}
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        # 变长 list：ANN 不可用，dim 未知
        return {"dim": -1, "is_fixed_size_list": False}
    return None


def _cols_of(view: Any) -> list[str]:
    return [f.name for f in view.schema()] if view is not None else []


def _extract_fixture_bundle(record_path: str, run_result: Mapping[str, Any], root: str | None) -> dict[str, Any]:
    from runner.fixture_bundle import FixtureBundleError, compute_bundle, load_record, verify

    try:
        record = load_record(record_path)
        computed = compute_bundle(record, root)
    except (FixtureBundleError, OSError, ValueError) as exc:
        return {"ok": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    errors = verify(record, computed)
    ran = run_result.get("fixture_bundle") or {}
    if not ran.get("verified"):
        errors.append("run manifest has no verified fixture bundle (run was not checked against the freeze record)")
    elif ran.get("bundle_sha256") != record.get("bundle_sha256"):
        errors.append(f"run used bundle {str(ran.get('bundle_sha256'))[:16]}… != frozen {str(record.get('bundle_sha256'))[:16]}…")
    return {"ok": not errors, "errors": errors, "bundle_sha256": computed["bundle_sha256"]}


def _extract_id_expectation(idspec: Mapping[str, Any], primary: Any, root: str | None,
                            open_errors: dict[str, str]) -> dict[str, Any]:
    from runner.id_expectations import compare_kept_ids, load_expected, verify_expected_hash

    exp_path = _resolve_path(str(idspec["expected"]), root)
    if exp_path is None:
        return {"readable": False, "error": f"expected file not found: {idspec['expected']}"}
    man_path = _resolve_path(str(idspec["manifest"]), root)
    if man_path is None:
        return {"readable": False, "error": f"fixture manifest not found: {idspec['manifest']}"}
    hash_error = verify_expected_hash(exp_path, man_path)
    if hash_error:
        return {"readable": False, "error": hash_error}
    if primary is None:
        return {"readable": False, "error": "primary Lance output not readable"}
    try:
        ids = primary.column_values(idspec["id_field"])
    except Exception as exc:  # noqa: BLE001 — 产物里没有 ID 列就无法按 ID 核对，如实记
        open_errors[idspec["id_field"]] = f"id_expectations: {type(exc).__name__}: {exc}"
        return {"readable": False, "error": f"id column {idspec['id_field']!r} not readable"}
    return {"readable": True, **compare_kept_ids(load_expected(exp_path), ids)}


def _extract_pdf_deep(
    contract: Mapping[str, Any], views: Mapping[str, Any], open_errors: dict[str, str],
) -> dict[str, Any]:
    """PDF 深度合同观察：读 5 表算父子/守恒/枚举/溯源事实（不 silent pass，读不到即 readable=False）。"""
    docv = views.get(contract.get("documents_output"))
    pagev = views.get(contract.get("pages_output"))
    blockv = views.get(contract.get("blocks_output"))
    chunkv = views.get(contract.get("chunks_output"))
    failv = views.get(contract.get("failures_output"))
    tablev = views.get(contract.get("tables_output")) if contract.get("tables_output") else None
    need = [docv, pagev, blockv, chunkv, failv]
    if contract.get("tables_output"):  # T2：pdf_tables 必可回读
        need.append(tablev)
    obs: dict[str, Any] = {"readable": all(v is not None for v in need)}
    obs["document_columns"] = _cols_of(docv)
    obs["page_columns"] = _cols_of(pagev)
    obs["block_columns"] = _cols_of(blockv)
    obs["chunk_columns"] = _cols_of(chunkv)
    obs["failure_columns"] = _cols_of(failv)
    obs["table_columns"] = _cols_of(tablev)
    if not obs["readable"]:
        return obs
    try:
        page_ids = pagev.column_values("page_id")
        page_src = pagev.column_values("text_source")
        page_ocr = pagev.column_values("ocr_status")
        page_char = pagev.column_values("char_count")
        page_blockn = pagev.column_values("block_count")
        page_parent = pagev.column_values("parent_id")
        doc_status = docv.column_values("document_status")
        f_scope = failv.column_values("scope")
        f_code = failv.column_values("failure_code")
        f_entity = failv.column_values("entity_id")
        block_ids = set(blockv.column_values("block_id"))
        chunk_src = chunkv.column_values("source_block_ids")  # list<str> per chunk

        obs["text_source_values"] = sorted({str(v) for v in page_src})
        obs["ocr_status_values"] = sorted({str(v) for v in page_ocr})
        obs["document_status_values"] = sorted({str(v) for v in doc_status})
        obs["failure_scope_values"] = sorted({str(v) for v in f_scope})
        obs["failure_codes"] = sorted({str(v) for v in f_code})

        # 页守恒：page_id 唯一（每成功打开的页恰一行）
        obs["pages_unique"] = len(page_ids) == len(set(page_ids))

        # ocr 页 char_count>0
        obs["ocr_pages_char_ok"] = all(
            int(c or 0) > 0 for s, c in zip(page_src, page_char) if str(s) == "ocr")

        # none 页：零块 + 恰一条 page/no_text_extractable 失败
        none_pages = [str(pid) for pid, s in zip(page_ids, page_src) if str(s) == "none"]
        obs["none_pages_no_block_ok"] = all(
            int(bn or 0) == 0 for s, bn in zip(page_src, page_blockn) if str(s) == "none")
        page_ntx = {}  # page_id -> count of (scope=page, no_text_extractable) failures
        for sc, code, ent in zip(f_scope, f_code, f_entity):
            if str(sc) == "page" and str(code) == "no_text_extractable":
                page_ntx[str(ent)] = page_ntx.get(str(ent), 0) + 1
        obs["none_pages_one_failure_ok"] = all(page_ntx.get(p, 0) == 1 for p in none_pages)

        # chunk↔block 溯源：source_block_ids 每个 id 存在于 blocks
        prov_ok = True
        for ids in chunk_src:
            for bid in (ids or []):
                if str(bid) not in block_ids:
                    prov_ok = False
                    break
            if not prov_ok:
                break
        obs["chunk_block_provenance_ok"] = prov_ok

        # 文档级失败 → 该文档零页
        doc_fail_objs = {str(e) for sc, code, e in zip(f_scope, f_code, f_entity)
                         if str(sc) == "document" and str(code) in ("file_missing", "pdf_open_failed")}
        pages_of_objs = {str(p) for p in page_parent}
        obs["doc_open_failure_zero_pages_ok"] = doc_fail_objs.isdisjoint(pages_of_objs)

        # T2：pdf_tables.parent_id 指向存在 page_id（父链）+ cells_json 可解析且保 null（非扁平/空串伪造）
        if tablev is not None:
            page_id_set = set(page_ids)
            t_parents = tablev.column_values("parent_id")
            obs["tables_parent_link_ok"] = all(str(p) in page_id_set for p in t_parents)
            cells_ok = True
            has_null = False
            for raw in tablev.column_values("cells_json"):
                if raw is None:
                    continue
                try:
                    parsed = json.loads(raw)
                except Exception:
                    cells_ok = False
                    break
                if isinstance(parsed, list):
                    for r in parsed:
                        if isinstance(r, list) and any(c is None for c in r):
                            has_null = True
            obs["cells_json_parse_ok"] = cells_ok
            obs["cells_json_has_null"] = has_null  # 观测：至少一处保留了原始 null（不强制）
    except Exception as exc:  # noqa: BLE001 — 读不到即判不可回读
        open_errors["pdf_deep"] = f"{type(exc).__name__}: {exc}"
        obs["readable"] = False
    return obs


def _extract_ad_deep(
    contract: Mapping[str, Any], views: Mapping[str, Any], open_errors: dict[str, str],
) -> dict[str, Any]:
    """AD 深度观察：读 7 表算守恒(object XOR frame/failure)/自然键唯一/枚举/JSON 可解析。"""
    names = {k: contract.get(f"{k}_output") for k in
             ("objects", "samples", "frames", "sensors", "calibrations", "ego_poses", "failures")}
    v = {k: views.get(n) for k, n in names.items()}
    obs: dict[str, Any] = {"readable": all(x is not None for x in v.values())}
    for k in v:
        obs[f"{k}_columns"] = _cols_of(v[k])
    if not obs["readable"]:
        return obs
    try:
        object_ids = list(v["objects"].column_values("object_id"))
        frame_root = list(v["frames"].column_values("root_object_id"))
        fail_root = list(v["failures"].column_values("root_object_id"))
        obs["channel_values"] = sorted({str(x) for x in v["sensors"].column_values("channel")})
        obs["modality_values"] = sorted({str(x) for x in v["sensors"].column_values("modality")})
        obs["failure_codes"] = sorted({str(x) for x in v["failures"].column_values("failure_code")})
        obs["failure_scopes"] = sorted({str(x) for x in v["failures"].column_values("scope")})

        # 守恒：每 object 恰 frame XOR failure（frame/failure 各自 root 唯一 + 互斥 + 全覆盖）
        fr_set, fl_set, obj_set = set(frame_root), set(fail_root), set(object_ids)
        obs["frame_root_unique"] = len(frame_root) == len(fr_set)
        obs["failure_root_unique"] = len(fail_root) == len(fl_set)
        obs["object_frame_xor_failure_ok"] = bool(
            len(frame_root) == len(fr_set) and len(fail_root) == len(fl_set)
            and fr_set.isdisjoint(fl_set) and (fr_set | fl_set) == obj_set)

        # 自然键唯一（各维表）
        nk = contract.get("natural_key_unique") or {}
        uniq: dict[str, bool] = {}
        tbl_key = {"ad_samples": "samples", "ad_sensors": "sensors",
                   "ad_calibrations": "calibrations", "ad_ego_poses": "ego_poses"}
        for tbl, col in nk.items():
            view = v.get(tbl_key.get(tbl))
            if view is not None:
                vals = list(view.column_values(col))
                uniq[tbl] = len(vals) == len(set(vals))
        obs["natural_key_unique_ok"] = all(uniq.values()) if uniq else True
        obs["natural_key_unique_detail"] = uniq

        # JSON 结构列可解析（非空须 json.loads 成功）
        jparse_ok = True
        for tbl, cols in (contract.get("json_structure_columns") or {}).items():
            view = v.get(tbl_key.get(tbl))
            if view is None:
                continue
            for col in cols:
                for raw in view.column_values(col):
                    if raw is None:
                        continue
                    try:
                        json.loads(raw)
                    except Exception:
                        jparse_ok = False
                        break
        obs["json_structure_parse_ok"] = jparse_ok
    except Exception as exc:  # noqa: BLE001
        open_errors["ad_deep"] = f"{type(exc).__name__}: {exc}"
        obs["readable"] = False
    return obs


_HC_BASE_KEYS = ("sensor_index", "sensor_records", "sensor_failures", "sample_context", "object_frames",
                 "failures", "projections", "lidar_support", "candidates", "trends", "events", "scene_stats",
                 "clips")
_HC_MODEL_KEYS = ("descriptions", "embeddings", "query_results")
_HC_STAGE_I_KEYS = ("scene_stats", "clips", "query_results")




def _extract_ad_video_ingest(
    contract: Mapping[str, Any], run_result: Mapping[str, Any], open_errors: dict[str, str], root: str | None,
) -> dict[str, Any]:
    """AD 视频入湖（A–E）观察：从产物独立复算入湖门禁。

    期望关键帧数取 bag 清单（生成脚本按 nuScenes 元数据记录），与 runner 用的元数据计数是两条独立来源；
    bag/stream rollup 都从文件重算，与 run_result 声明的指纹比对（stream rollup = dataloader 任务的冻结输入）。
    """
    obs: dict[str, Any] = {"readable": False}
    try:
        from runner.ad_video_common import bag_rollup
        from runner.ad_video_rosbag_ingest import ingest_gates, lance_table_rollup, stream_rollup_of
        outs = run_result.get("lance_outputs") or {}
        fpath = _resolve_path(str(outs[contract["video_ingest_output"]]), root) or Path(
            str(outs[contract["video_ingest_output"]]))
        out_dir = fpath.parent
        bm_path = _resolve_path(str(run_result["bag_manifest"]), root) or Path(str(run_result["bag_manifest"]))
        bm = json.loads(Path(bm_path).read_text(encoding="utf-8"))
        want_key = sum(int(x["n_key_frames"]) for x in bm["streams"])
        g = ingest_gates(out_dir, bm, want_key, int(run_result["gop_size"]))
        fps = run_result.get("fingerprints") or {}
        bv = run_result.get("bag_verify") or {}
        frozen_out = run_result.get("frozen_output") or {}
        frames_uri = outs.get("ad_video_frames")
        streams_uri = outs.get("ad_video_streams")
        obs.update({
            "readable": True,
            "gates": {k: bool(v["ok"]) for k, v in g["gates"].items()},
            "gate_detail": {k: v for k, v in g["gates"].items() if not v["ok"]},
            "failure_counts": dict(g["gates"]["failure_codes_known"]["counts"]),
            "bag_rollup_ok": bag_rollup(bm["bags"]) == fps.get("bag_rollup_sha256"),
            "stream_rollup_ok": stream_rollup_of(out_dir) == fps.get("stream_rollup_sha256"),
            "frames_table_rollup_ok": bool(frozen_out.get("frames_rollup_sha256")) and frames_uri is not None
                                      and lance_table_rollup(str(_resolve_path(str(frames_uri), root) or frames_uri))
                                      == frozen_out.get("frames_rollup_sha256"),
            "streams_table_rollup_ok": bool(frozen_out.get("streams_rollup_sha256")) and streams_uri is not None
                                       and lance_table_rollup(str(_resolve_path(str(streams_uri), root) or streams_uri))
                                       == frozen_out.get("streams_rollup_sha256"),
            "scope_frozen": bool((run_result.get("scope") or {}).get("frozen")),
            "bag_verify_mode": bv.get("mode"),
            "bag_rollup_committed": bool(bv.get("frozen_rollup_sha256"))
                                    and bv.get("frozen_rollup_sha256") == fps.get("bag_rollup_sha256"),
            "stages_run": list(run_result.get("stages_run") or []),
        })
        import lance
        obs["columns"] = {t: list(lance.dataset(str(_resolve_path(str(u), root) or Path(str(u)))).schema.names)
                          for t, u in outs.items()}
    except Exception as exc:  # noqa: BLE001 — 读不到即不可回读，不 silent pass
        open_errors["ad_video_ingest"] = f"{type(exc).__name__}: {exc}"
        obs["readable"] = False
    return obs


def _extract_ad_video_dataloader(
    contract: Mapping[str, Any], run_result: Mapping[str, Any], open_errors: dict[str, str], root: str | None,
) -> dict[str, Any]:
    """AD 视频 dataloader（F–I）：读取真实请求/结果/oracle/range 表重新跑门禁。"""
    from runner.ad_video_gop_dataloader import dataloader_gates

    frozen = run_result.get("frozen_input") or {}
    outputs = run_result.get("lance_outputs") or {}
    req_uri = outputs.get("ad_video_requests")
    if not req_uri or not frozen.get("frames_uri") or not frozen.get("streams_uri"):
        return {"readable": False, "error": "缺 requests 输出或 frozen_input"}
    req_path = _resolve_path(str(req_uri), root)
    frames_path = _resolve_path(str(frozen["frames_uri"]), root)
    streams_path = _resolve_path(str(frozen["streams_uri"]), root)
    if req_path is None or frames_path is None or streams_path is None:
        return {"readable": False, "error": "请求表或冻结输入路径不可访问"}
    try:
        facts = {"paths": (run_result.get("scope") or {}).get("paths"),
                 "path_metrics": run_result.get("path_metrics") or {},
                 "rounds_consistent": run_result.get("rounds_consistent"),
                 "timing_boundary": run_result.get("timing_boundary"),
                 "exec_config": run_result.get("exec_config") or {}}
        stream_root = _resolve_path(str(frozen["stream_root"]), root) if frozen.get("stream_root") else None
        # 重新从 stream.bin 顺序完整解码、独立重算期望区间，不信任 run_result 里的 gates
        checked = dataloader_gates(req_path.parent, frames_path, streams_path, frozen, facts, stream_root=stream_root)
        import lance
        columns = {name: lance.dataset(str(_resolve_path(str(uri), root))).schema.names
                   for name, uri in outputs.items() if _resolve_path(str(uri), root) is not None}
        return {"readable": True, **checked, "columns": columns,
                "formal_input": bool(frozen.get("verified")),
                "tensor_spec": run_result.get("tensor_spec") or {},
                "exec_config": run_result.get("exec_config") or {}}
    except Exception as exc:  # noqa: BLE001
        open_errors["ad_video_dataloader"] = f"{type(exc).__name__}: {exc}"
        return {"readable": False, "error": str(exc)}


def _extract_ad_video_chain(
    contract: Mapping[str, Any], run_result: Mapping[str, Any], open_errors: dict[str, str], root: str | None,
) -> dict[str, Any]:
    """视频处理 pipeline：不信记录的结论，重读入湖与各形状取帧的结果，重算绑定门，并重跑两段各自的 golden。"""
    from runner.ad_video_chain import DATALOADER_ID, INGEST_ID, _dataloader_run, chain_coverage, chain_gates, route_agreement
    from runner.ad_video_gop_dataloader import load_ingest_result
    from runner.golden_acceptance import check_golden

    steps = run_result.get("steps") or []
    try:
        golden = json.loads((Path(__file__).resolve().parents[1] / "configs" / "golden_acceptance.json")
                            .read_text(encoding="utf-8"))
        contracts = {p: {**golden["defaults"], **golden["pipelines"][p], "pipeline_id": p}
                     for p in (INGEST_ID, DATALOADER_ID)}
        ingest, dls, sub_errors = None, {}, []
        for step in steps:
            path = _resolve_path(str(step.get("result_json")), root)
            if path is None:
                raise FileNotFoundError(f"结果不可访问: {step.get('result_json')}")
            raw = json.loads(path.read_text(encoding="utf-8"))
            if step.get("task") == INGEST_ID:
                ingest = load_ingest_result(path)
                run, sub = ingest, contracts[INGEST_ID]
            elif step.get("task") == DATALOADER_ID:
                run = _dataloader_run(raw)
                dls[str(step.get("label") or step.get("shape"))] = run
                sub = contracts[DATALOADER_ID]
            else:
                raise ValueError(f"未知步骤 {step.get('task')!r}")
            sub_errors += check_golden(sub, extract_observed(run, sub, root=root))
        if ingest is None:
            raise ValueError("缺入湖结果")
        required_paths = contract.get("video_chain_required_paths") or ()
        checked = chain_gates(ingest, dls, contract.get("video_chain_required_shapes") or (), required_paths)
        # 路线一致性从两边落盘表重算，不读父结果里的记录
        agreement = route_agreement(dls, required_paths, resolve=lambda uri: _resolve_path(uri, root))
        checked["gates"]["routes_identical"] = agreement["all_ok"]
        checked["details"]["route_agreement"] = agreement
        coverage = chain_coverage(dls)
        scope = run_result.get("scope") or {}
        checked["gates"]["coverage_record_matches"] = all(scope.get(k) == value for k, value in coverage.items())
        checked["details"]["expected_coverage"] = coverage
        checked["gates"]["bag_rollup_current"] = checked["gates"]["bag_rollup_current"] and \
            scope.get("tier") == (ingest.get("scope") or {}).get("tier") and \
            (run_result.get("fingerprints") or {}).get("bag_rollup_sha256") == \
            (ingest.get("fingerprints") or {}).get("bag_rollup_sha256")
        return {"readable": True, "gates": checked["gates"], "details": checked["details"], "sub_errors": sub_errors}
    except Exception as exc:  # noqa: BLE001
        open_errors["ad_video_chain"] = f"{type(exc).__name__}: {exc}"
        return {"readable": False, "error": str(exc)}




def extract_observed(
    run_result: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    root: str | None = None,
    lance_reader: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """把 run manifest + 真实 Lance 产物提取成 check_golden 消费的 observed dict。

    root 缺省读环境变量 VOLC_DE_BENCH_ROOT（解析相对 Lance 路径），不硬编码任何绝对路径。
    """
    reader = lance_reader or _default_lance_reader  # 调用时解析，便于单测注入
    if root is None:
        root = os.environ.get("VOLC_DE_BENCH_ROOT")

    observed: dict[str, Any] = {"status": run_result.get("status")}

    # --- 打开所有声明的 Lance 产物 ---
    lance_outputs = dict(run_result.get("lance_outputs") or {})
    # 运行器记录了本次写出的 Lance 版本：按版本打开，之后同路径被覆盖也读不到别的轮次
    versions = dict(run_result.get("lance_output_versions") or {})
    views: dict[str, Any] = {}
    open_errors: dict[str, str] = {}
    for name, path in lance_outputs.items():
        # 解析到磁盘路径；解析不到仍把原路径交给 reader（默认 reader 会打不开而如实记错，
        # 注入 reader 则可自行匹配假路径）——不预先 silent skip。
        resolved = _resolve_path(str(path), root) or Path(str(path))
        try:
            views[name] = reader(resolved, versions[name]) if name in versions else reader(resolved)
        except Exception as exc:  # noqa: BLE001 — 打不开就是不可回读，如实记
            open_errors[name] = f"{type(exc).__name__}: {exc}"
    # 声明了产物才谈可回读；全部成功打开才算 readable
    observed["lance_readable"] = bool(lance_outputs) and len(views) == len(lance_outputs)
    if open_errors:
        observed["lance_open_errors"] = open_errors

    # --- 主输出：rows / columns / vector 维度（Lance schema 权威）---
    primary_name = run_result.get("primary_output")
    if primary_name is None and len(lance_outputs) == 1:
        primary_name = next(iter(lance_outputs))
    primary = views.get(primary_name) if primary_name is not None else None

    # output_rows：优先真实 Lance count，否则透传
    if primary is not None:
        try:
            observed["output_rows"] = primary.count_rows()
        except Exception as exc:  # noqa: BLE001
            open_errors[primary_name] = f"count_rows: {type(exc).__name__}: {exc}"
            observed["lance_readable"] = False
            observed["output_rows"] = run_result.get("output_rows")
    else:
        observed["output_rows"] = run_result.get("output_rows")

    # columns：透传 run 报告的列 ∪ 主 Lance schema（schema 为准补全）
    columns: dict[str, Any] = dict(run_result.get("columns") or {})
    vector_columns: dict[str, Any] = dict(run_result.get("vector_columns") or {})
    if primary is not None:
        try:
            for field in primary.schema():
                columns[field.name] = str(field.type)
                vinfo = _vector_info_from_field(field)
                if vinfo is not None:
                    vector_columns[field.name] = vinfo
        except Exception as exc:  # noqa: BLE001
            open_errors[primary_name] = f"schema: {type(exc).__name__}: {exc}"
            observed["lance_readable"] = False
    observed["columns"] = columns
    observed["vector_columns"] = vector_columns

    # --- fingerprint 一致性：显式覆盖 > present 且非空 ---
    fps = run_result.get("fingerprints") or {}
    explicit = run_result.get("fingerprints_consistent") or {}
    fp_ok: dict[str, bool] = {}
    for name in contract.get("required_fingerprints", []):
        if name in explicit:
            fp_ok[name] = bool(explicit[name])
        else:
            fp_ok[name] = bool(fps.get(name))
    observed["fingerprints_ok"] = fp_ok

    # --- 两层 parent_id 链路：读 child.child_key ⊆ parent.parent_key（无孤儿）---
    link_ok: dict[str, bool] = {}
    for link in run_result.get("parent_links") or []:
        name = link.get("name")
        if not name:
            continue
        cview = views.get(link.get("child"))
        pview = views.get(link.get("parent"))
        if cview is None or pview is None:
            link_ok[name] = False  # 缺证据即判断链，不 silent pass
            continue
        try:
            child_vals = set(cview.column_values(link["child_key"]))
            parent_vals = set(pview.column_values(link["parent_key"]))
            link_ok[name] = child_vals <= parent_vals  # 空 child → 无孤儿 → True
        except Exception as exc:  # noqa: BLE001
            open_errors[name] = f"parent_link: {type(exc).__name__}: {exc}"
            link_ok[name] = False
    # run 未声明但 contract 要求的链路：留空 → check_golden 判断链（不 silent pass）
    observed["parent_link_ok"] = link_ok

    # --- 派生代表帧：三表(segments/frames/frame_failures)集合守恒 + 一段一帧 + payload ---
    dfspec = contract.get("derived_frame")
    if dfspec:
        df_obs: dict[str, Any] = {}
        segv = views.get(dfspec.get("segments_output"))
        frv = views.get(dfspec.get("frames_output"))
        failv = views.get(dfspec.get("failures_output"))
        df_obs["readable"] = all(v is not None for v in (segv, frv, failv))
        try:
            seg_set = set(segv.column_values("segment_id")) if segv else set()
            fr_parents = frv.column_values("parent_id") if frv else []
            fail_segs = failv.column_values("segment_id") if failv else []
            fr_set, fail_set = set(fr_parents), set(fail_segs)
            # 集合守恒:每段恰好落"成功帧"或"失败"之一——各自无重复 + 互斥 + 全覆盖。
            # 只比总数会漏"重复一段+漏另一段"这种蒙混,故验集合。
            frames_unique = len(fr_parents) == len(fr_set)
            failures_unique = len(fail_segs) == len(fail_set)
            df_obs["frames_unique"] = frames_unique
            df_obs["failures_unique"] = failures_unique
            df_obs["frame_fail_disjoint"] = fr_set.isdisjoint(fail_set)
            df_obs["covers_all_segments"] = (fr_set | fail_set) == seg_set
            df_obs["frame_parent_link_ok"] = fr_set <= seg_set  # 帧父键无孤儿
            df_obs["conservation_by_segment_id"] = bool(
                frames_unique and failures_unique and fr_set.isdisjoint(fail_set)
                and (fr_set | fail_set) == seg_set)
            df_obs["one_frame_per_valid_segment"] = bool(frames_unique and fr_set <= seg_set)
            df_obs["n_frames"] = len(fr_parents)   # 成功帧数(require_success_frame 用)
            pcol = dfspec.get("payload_column")
            if pcol and frv is not None:
                vals = frv.column_values(pcol)
                df_obs["payload_nonempty"] = all(v is not None and len(v) > 0 for v in vals)
                # payload 二进制类型(Arrow schema 权威):非空字符串列也不合格
                import pyarrow as pa
                fld = next((f for f in frv.schema() if f.name == pcol), None)
                df_obs["payload_binary_ok"] = bool(
                    fld is not None and (pa.types.is_binary(fld.type) or pa.types.is_large_binary(fld.type)))
            df_obs["frame_columns"] = [f.name for f in frv.schema()] if frv is not None else []
            df_obs["failure_columns"] = [f.name for f in failv.schema()] if failv is not None else []
            df_obs["failure_codes"] = sorted({str(c) for c in (
                failv.column_values("failure_code") if failv is not None else [])})
        except Exception as exc:  # noqa: BLE001 — 读不到即判不可回读,不 silent pass
            open_errors["derived_frame"] = f"{type(exc).__name__}: {exc}"
            df_obs["readable"] = False
        observed["derived_frame"] = df_obs

    # --- PDF 深度合同(T0+T1)：5 表父子/守恒/枚举/溯源(configs/golden_acceptance.json) ---
    if contract.get("pages_output"):
        observed["pdf_deep"] = _extract_pdf_deep(contract, views, open_errors)

    # --- AD 深度合同(C3)：7 表实体/守恒/关系/枚举(configs/golden_acceptance.json) ---
    if contract.get("frames_output"):
        observed["ad_deep"] = _extract_ad_deep(contract, views, open_errors)

    # --- AD 视频入湖：从产物复算入湖门禁 + 冻结指纹 ---
    if contract.get("video_ingest_output"):
        observed["ad_video_ingest"] = _extract_ad_video_ingest(contract, run_result, open_errors, root)

    # --- AD 视频 dataloader：逐目标 oracle + range 规划 + 入湖冻结输入 ---
    if contract.get("video_dataloader_output"):
        observed["ad_video_dataloader"] = _extract_ad_video_dataloader(contract, run_result, open_errors, root)

    if contract.get("video_chain_output"):
        observed["ad_video_chain"] = _extract_ad_video_chain(contract, run_result, open_errors, root)

    # --- 难例挖掘 + 视频取帧联合产线：冻结清单 + 跨路线逐目标重新对拍 ---

    # --- AD hardcase：6 表守恒/子集/枚举（几何正确性由 devkit oracle 另验）---

    # --- filter 计数透传 ---
    if "filter_kept" in run_result:
        observed["filter_kept"] = run_result["filter_kept"]
    if "filter_dropped" in run_result:
        observed["filter_dropped"] = run_result["filter_dropped"]

    # --- JSON 字符串列 schema：解析列内 JSON，收集"所有行都含"的键 + 各枚举字段观察到的取值 ---
    # 用于 ad_index_json 这类"结构装在字符串列里"的产物：Lance schema 只看到 string，
    # 真正的业务 schema(必需键/index_status 枚举)须解析 JSON 才能校验。
    json_col_obs: dict[str, Any] = {}
    for jcol, spec in (contract.get("json_columns") or {}).items():
        if primary is None:
            json_col_obs[jcol] = {"readable": False}
            continue
        try:
            raw_vals = list(primary.column_values(jcol))
        except Exception as exc:  # noqa: BLE001 — 读不到该列即不可回读，如实记
            open_errors[jcol] = f"json_column: {type(exc).__name__}: {exc}"
            json_col_obs[jcol] = {"readable": False}
            continue
        recs: list[dict] = []
        parse_ok = True
        for v in raw_vals:
            try:
                r = json.loads(v) if isinstance(v, str) else v
                if not isinstance(r, dict):
                    raise ValueError
                recs.append(r)
            except Exception:  # noqa: BLE001 — 有行解析不出 dict = schema 不达标
                parse_ok = False
        common_keys = set(recs[0]) if recs else set()
        for r in recs[1:]:
            common_keys &= set(r)
        enum_seen = {
            field: sorted({str(r.get(field)) for r in recs if field in r})
            for field in (spec.get("enums") or {})
        }
        json_col_obs[jcol] = {
            "readable": True,
            "parse_ok": parse_ok,
            "common_keys": sorted(common_keys),
            "enum_values": enum_seen,
            "row_count": len(recs),
        }
    observed["json_columns"] = json_col_obs

    # --- fixture bundle：按仓库冻结记录重新计算整套输入，并核对本次运行记录的已验证哈希 ---
    if contract.get("fixture_bundle"):
        observed["fixture_bundle"] = _extract_fixture_bundle(contract["fixture_bundle"], run_result, root)

    # --- 按冻结源文档 ID 核对期望（近重复去重 fixture）---
    idspec = contract.get("id_expectations")
    if idspec:
        observed["id_expectation"] = _extract_id_expectation(idspec, primary, root, open_errors)

    if open_errors:
        observed["lance_open_errors"] = open_errors
    return observed
