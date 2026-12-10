"""AD 视频处理 pipeline_ad_video：把入湖（A–E）和取帧（F–I）作为一条 pipeline 验收。

两段的算子和结果 JSON 不变，这里只做编排结果和门禁：取帧读的必须正是这次入湖的冻结产物，两段各自的 golden
都要过，要求的请求形状和解码路线要到齐。两段耗时分开报告，不相加：入湖每个录制包一次，取帧按请求反复执行。

对比的两条路线是 PyAV 对照（B2，开源 Lance）和 Lance 动态库媒体引擎（E，fork 构建）。两者只能跑在各自的 Lance
环境里，所以同一形状有两次取帧运行，标签为 ``<shape>/pyav`` 和 ``<shape>/engine``；门禁要求两次的请求和执行配置
相同，并逐目标比对两条路线的像素。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from runner.ad_video_gop_dataloader import FREEZE_KEYS, load_ingest_result
from runner.ad_video_rosbag_ingest import DEFAULT_TIERS_CONFIG

PIPELINE_ID = "pipeline_ad_video"
INGEST_ID = "pipeline_ad_video_rosbag_ingest"
DATALOADER_ID = "pipeline_ad_video_gop_dataloader"
PYAV_PATHS = ("b1", "b2", "seq")
ENGINE_PATH = "e"
B_ROUTE_LANCE_VERSION = "8.0.1"   # 对照组固定开源 PyPI 版本，见 deploy/benchmark_env_pins.yml
# 正式资格门：只决定 formal，不决定执行是否成功（status）。本地执行器跑通是成功的调试运行，但不是正式结果。
FORMAL_ELIGIBILITY_GATES = ("ray_runner",)
ROUTE_GATES = ("routes_same_requests", "routes_same_exec", "b_routes_open_source_lance", "e_route_current_engine")
TIMING = {"analysis_scope": "video_processing",
          "video_processing": "从冻结请求交给 Daft 到张量物化，见各形状结果的 path_metrics",
          "other_stages": "构建与入湖照常计时、单独报告（见 build 与 steps 里入湖结果的分阶段指标），不属于当前分析范围",
          "rule": "各段分别报告，不相加；路线对比只在同一形状、同机、同线程档内"}


def _dataloader_run(value: Mapping[str, Any]) -> dict[str, Any]:
    value = value.get(DATALOADER_ID, value)
    return dict(value.get("run_result", value))


def run_shape(label: str) -> str:
    """运行标签 ``<shape>[/<route>]`` 里的请求形状。"""
    return str(label).split("/", 1)[0]


def _by_shape(dataloaders: Mapping[str, Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    shapes: dict[str, list[Mapping[str, Any]]] = {}
    for label, run in dataloaders.items():
        shapes.setdefault(run_shape(label), []).append(run)
    return shapes


def _exec_key(run: Mapping[str, Any]) -> tuple:
    cfg = run.get("exec_config") or {}
    return tuple(cfg.get(k) for k in ("runner", "ray_num_cpus", "partitions", "udf_concurrency", "udf_batch_size",
                                      "batches_per_query", "thread_tier", "udf_lifecycle",
                                      "worker_tensor_size")) + (run.get("rounds"),)


def _route_gates(dataloaders: Mapping[str, Mapping[str, Any]], required_paths: Sequence[str]) -> tuple[dict, dict]:
    """PyAV 对照与媒体引擎的可比性。合同不要求 E 时不适用，全部记为通过。"""
    if ENGINE_PATH not in required_paths:
        return {gate: True for gate in ROUTE_GATES}, {}
    shapes = _by_shape(dataloaders)
    diff_requests = sorted(s for s, runs in shapes.items()
                           if None in {r.get("request_rollup_sha256") for r in runs}
                           or len({r.get("request_rollup_sha256") for r in runs}) != 1)
    diff_exec = sorted(s for s, runs in shapes.items() if len({_exec_key(r) for r in runs}) != 1)
    wrong_b = sorted(label for label, r in dataloaders.items()
                     if set((r.get("scope") or {}).get("paths") or []) & set(PYAV_PATHS)
                     and (r.get("exec_config") or {}).get("lance_version") != B_ROUTE_LANCE_VERSION)
    wrong_e = sorted(label for label, r in dataloaders.items()
                     if ENGINE_PATH in ((r.get("scope") or {}).get("paths") or [])
                     and r.get("media_engine_generation") != "current")
    return ({"routes_same_requests": not diff_requests, "routes_same_exec": not diff_exec,
             "b_routes_open_source_lance": not wrong_b, "e_route_current_engine": not wrong_e},
            {"routes_diff_requests": diff_requests, "routes_diff_exec": diff_exec,
             "b_route_wrong_lance": wrong_b, "e_route_not_current": wrong_e})


def route_agreement(dataloaders: Mapping[str, Mapping[str, Any]], required_paths: Sequence[str],
                    resolve: Callable[[str], Path | None] | None = None) -> dict[str, Any]:
    """从落盘表逐目标比对同一形状下各路线的状态、失败码和 RGB sha，不信运行自报的结论。"""
    if ENGINE_PATH not in required_paths:
        return {"applicable": False, "all_ok": True, "by_shape": {}, "diffs": []}
    import lance

    tables: dict[str, dict[str, dict[tuple, tuple]]] = {}
    for label, run in dataloaders.items():
        uri = (run.get("lance_outputs") or {}).get("ad_video_target_results")
        path = (resolve(str(uri)) if resolve else uri) if uri else None
        if path is None:
            return {"applicable": True, "all_ok": False, "by_shape": {}, "diffs": [[label, "结果表缺失或不可访问"]]}
        version = (run.get("lance_output_versions") or {}).get("ad_video_target_results")
        rows = lance.dataset(str(path), version=version).to_table(
            columns=["path", "batch_id", "slot", "status", "failure_code", "rgb_sha256"]).to_pylist()
        for row in rows:
            tables.setdefault(run_shape(label), {}).setdefault(str(row["path"]), {})[(row["batch_id"], int(row["slot"]))] = \
                (row["status"], row["failure_code"], row["rgb_sha256"])
    by_shape: dict[str, Any] = {}
    diffs: list[list[Any]] = []
    for shape, routes in sorted(tables.items()):
        missing = sorted(set(required_paths) - set(routes))
        base_path = str(required_paths[0])
        base = routes.get(base_path) or {}
        n_ok = 0
        for path in sorted(set(required_paths) & set(routes)):
            if routes[path].keys() != base.keys():
                diffs.append([shape, path, "目标集合不同"])
        for key, value in base.items():
            same = all((routes.get(p) or {}).get(key) == value for p in required_paths)
            ok = same and value[0] == "ok" and value[2] is not None
            n_ok += ok
            if not ok and len(diffs) < 20:
                diffs.append([shape, list(key), {p: (routes.get(p) or {}).get(key) for p in required_paths}])
        by_shape[shape] = {"targets": len(base), "identical_ok": n_ok, "missing_paths": missing}
    required_shapes_ok = bool(by_shape) and all(v["targets"] > 0 and not v["missing_paths"] and v["identical_ok"] == v["targets"]
                                                for v in by_shape.values())
    return {"applicable": True, "all_ok": required_shapes_ok and not diffs, "by_shape": by_shape, "diffs": diffs}


def route_comparison(dataloaders: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """同一形状下各路线的诊断指标；formal_perf=false，不是性能结论。"""
    comparison: dict[str, Any] = {}
    for label, run in sorted(dataloaders.items()):
        for path, metrics in (run.get("path_metrics") or {}).items():
            comparison.setdefault(run_shape(label), {})[path] = {
                "lance_version": (run.get("exec_config") or {}).get("lance_version"),
                **{k: v for k, v in metrics.items()
                   if k not in ("windows", "media_engine", "udf_worker_pids", "decoder_threads_env_seen")}}
    return comparison


def validate_ingest_for_tier(ingest: Mapping[str, Any], tier: str) -> None:
    """拒绝把另一档已冻结的入湖结果伪装成当前总入口的输入。"""
    actual = (ingest.get("scope") or {}).get("tier")
    if actual != tier:
        raise ValueError(f"--tier={tier!r} 与入湖结果 tier={actual!r} 不一致")
    if ingest.get("status") != "ok" or not ingest.get("formal"):
        raise ValueError("复用的入湖结果不是 formal 成功结果")
    if not ingest.get("frozen_output"):
        raise ValueError("复用的入湖结果缺 frozen_output")
    if not bag_freeze_matches(ingest):
        raise ValueError("入湖 bag_rollup_sha256 与当前配置冻结值不一致或尚未冻结，拒绝复用")


def validate_current_b1_ingest(ingest: Mapping[str, Any], tier: str, manifest_path: Path) -> None:
    """Bind a functional B1 run to its freshly ingested bag when no published rollup exists."""
    if ingest.get("formal"):
        return validate_ingest_for_tier(ingest, tier)
    scope = ingest["scope"]
    verify = ingest["bag_verify"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = ingest["gates"]["gates"]["conservation"]
    if (ingest.get("status") != "ok" or scope["tier"] != tier
            or Path(ingest["bag_manifest"]).resolve() != manifest_path.resolve()
            or manifest["names_sha256"] != scope["scene_names_sha256"]
            or not manifest["bag_rollup_sha256"]
            or manifest["bag_rollup_sha256"] != ingest["fingerprints"]["bag_rollup_sha256"]
            or scope["freeze_state"] != "unfrozen" or verify["frozen_rollup_sha256"] is not None
            or verify["mode"] != "sha" or not verify["verified"]
            or not ingest["gates"]["all_ok"] or counts["failures"] != 0 or counts["frames"] < 1
            or not ingest.get("frozen_output")):
        raise ValueError("fresh B1 input failed bag identity, ingest quality or frame conservation checks")


def bag_freeze_matches(ingest: Mapping[str, Any]) -> bool:
    scope = ingest.get("scope") or {}
    tier, profile = scope.get("tier"), scope.get("video_profile", "rgb24")
    config = json.loads(Path(DEFAULT_TIERS_CONFIG).read_text(encoding="utf-8"))
    slot = (config.get("tiers") or {}).get(tier) or {}
    if profile != "rgb24":
        slot = (slot.get("profiles") or {}).get(profile) or {}
    expected = slot.get("bag_rollup_sha256")
    if not expected:   # 首次构建确立冻结值：只认本档配置允许、且入湖结果自己标明 first_build 的
        return bool(slot.get("freeze_on_first_build")) and scope.get("freeze_state") == "first_build"
    return (ingest.get("fingerprints") or {}).get("bag_rollup_sha256") == expected


def chain_coverage(dataloaders: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """从子结果生成唯一的覆盖范围表示，构建与 golden 共用。"""
    coverage = {}
    for shape, run in sorted(dataloaders.items()):
        scope = run.get("scope") or {}
        mode = "full" if (scope.get("batch_limit", "missing") is None and scope.get("batch_stride") == 1
                          and scope.get("request_source") == "frames_table"
                          and scope.get("request_file") is False) else "sampled"
        coverage[shape] = {**{key: scope.get(key) for key in ("batches", "batch_limit", "batch_stride")},
                           "coverage_mode": mode}
    mode = "full" if coverage and all(s["coverage_mode"] == "full" for s in coverage.values()) else "sampled"
    return {"shape_coverage": coverage, "coverage_mode": mode}


def _runner_label(run: Mapping[str, Any]) -> str | None:
    """取帧子结果的 Daft 执行器；ExecConfig 里的 native 即本地执行器，统一记为 local。"""
    runner = (run.get("exec_config") or {}).get("runner")
    return "local" if runner == "native" else runner


def chain_runners(ingest: Mapping[str, Any], dataloaders: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {"ingest": ingest.get("exec_runner"),
            "dataloaders": {label: _runner_label(run) for label, run in sorted(dataloaders.items())}}


def _execution_ok(gates: Mapping[str, bool]) -> bool:
    return all(ok for gate, ok in gates.items() if gate not in FORMAL_ELIGIBILITY_GATES)


def chain_gates(ingest: Mapping[str, Any], dataloaders: Mapping[str, Mapping[str, Any]],
                required_shapes: Sequence[str], required_paths: Sequence[str]) -> dict[str, Any]:
    """两段之间的绑定：取帧的冻结输入逐项等于入湖产出，形状和路线到齐且全部通过。

    ray_runner 始终计算：正式运行统一用 Ray，入湖和全部取帧都须在 Ray 上执行；本地执行器只作开发调试。
    它属于正式资格门（FORMAL_ELIGIBILITY_GATES）：execution_ok 不看它，all_ok（即 formal）要求它通过。
    """
    frozen = ingest.get("frozen_output") or {}
    missing_freeze_keys = {"ingest": [key for key in FREEZE_KEYS if frozen.get(key) is None]}
    for shape, run in dataloaders.items():
        expected = run.get("frozen_input") or {}
        missing = [key for key in FREEZE_KEYS if expected.get(key) is None]
        if missing:
            missing_freeze_keys[shape] = missing
    missing_freeze_keys = {name: keys for name, keys in missing_freeze_keys.items() if keys}
    unbound = sorted(shape for shape, run in dataloaders.items()
                     if missing_freeze_keys or any((run.get("frozen_input") or {}).get(k) != frozen.get(k)
                                                    for k in FREEZE_KEYS))
    wrong_scope = sorted(shape for shape, run in dataloaders.items()
                         if ((run.get("scope") or {}).get("shape")) != run_shape(shape))
    # 一个形状可以由两次运行（PyAV 对照 + 媒体引擎）合起来覆盖要求的路线
    shape_runs = _by_shape(dataloaders)
    missing_paths = {shape: sorted(set(required_paths) - {p for r in runs for p in (r.get("scope") or {}).get("paths") or []})
                     for shape, runs in shape_runs.items()}
    missing_paths = {k: v for k, v in missing_paths.items() if v}
    route_gates, route_details = _route_gates(dataloaders, required_paths)
    limited = {shape: (run.get("scope") or {}).get("batch_limit", "missing") for shape, run in dataloaders.items()
               if (run.get("scope") or {}).get("batch_limit", "missing") is not None}
    unsupported = []
    for shape, run in dataloaders.items():
        scope = run.get("scope") or {}
        if (scope.get("request_source") != "frames_table" or scope.get("request_file") is not False
                or type(scope.get("batch_stride")) is not int or scope["batch_stride"] < 1
                or type(scope.get("batches")) is not int or scope["batches"] < 1):
            unsupported.append(shape)
    gates = {
        "ingest_formal": ingest.get("status") == "ok" and bool(ingest.get("formal")),
        "dataloaders_formal": bool(dataloaders) and all(r.get("status") == "ok" and bool(r.get("formal"))
                                                        for r in dataloaders.values()),
        "required_shapes_present": set(required_shapes) <= set(shape_runs),
        "shape_labels_match": not wrong_scope,
        "required_paths_present": not missing_paths,
        "frozen_input_complete": not missing_freeze_keys,
        "dataloader_reads_this_ingest": not unbound,
        "no_batch_limit": not limited,
        "generated_request_scope": not unsupported,
        "bag_rollup_current": bag_freeze_matches(ingest),
        **route_gates,
    }
    runners = chain_runners(ingest, dataloaders)
    gates["ray_runner"] = (runners["ingest"] == "ray" and bool(dataloaders)
                           and all(r == "ray" for r in runners["dataloaders"].values()))
    return {"all_ok": all(gates.values()), "execution_ok": _execution_ok(gates), "gates": gates,
            "details": {"runners": runners, "unbound_shapes": unbound, "wrong_scope": wrong_scope, "missing_paths": missing_paths,
                        "missing_freeze_keys": missing_freeze_keys, "limited_shapes": limited,
                        "unsupported_request_shapes": sorted(unsupported), **route_details}}


def build_chain_result(ingest_result: str | Path, dataloader_results: Mapping[str, str | Path], *,
                       required_shapes: Sequence[str], required_paths: Sequence[str],
                       media: Mapping[str, Any] | None = None) -> dict[str, Any]:
    ingest = load_ingest_result(ingest_result)
    dls = {shape: _dataloader_run(json.loads(Path(p).read_text(encoding="utf-8")))
           for shape, p in dataloader_results.items()}
    checked = chain_gates(ingest, dls, required_shapes, required_paths)
    agreement = route_agreement(dls, required_paths)
    checked["gates"]["routes_identical"] = agreement["all_ok"]
    checked["details"]["route_agreement"] = agreement
    checked["all_ok"] = checked["all_ok"] and agreement["all_ok"]
    checked["execution_ok"] = _execution_ok(checked["gates"])
    frozen = ingest.get("frozen_output") or {}
    fp = ingest.get("fingerprints") or {}
    key = json.dumps({"ingest": fp.get("input_fingerprint"),
                      "dataloaders": {s: (r.get("fingerprints") or {}).get("input_fingerprint") for s, r in sorted(dls.items())}},
                     sort_keys=True)
    outputs = {"ad_video_frames": frozen.get("frames_uri")}
    # status 只看执行与正确性；formal 另须全部正式资格门通过（本地执行器跑通：status=ok、formal=false）
    return {"status": "ok" if checked["execution_ok"] else "failed", "formal": checked["all_ok"], "pipeline_id": PIPELINE_ID,
            "formal_blockers": sorted(g for g in FORMAL_ELIGIBILITY_GATES if not checked["gates"].get(g)),
            "scope": {"tier": (ingest.get("scope") or {}).get("tier"), "shapes": sorted({run_shape(s) for s in dls}),
                      "paths": sorted(set(required_paths)), **chain_coverage(dls)},
            "fingerprints": {"input_fingerprint": hashlib.sha256(key.encode()).hexdigest(),
                             "bag_rollup_sha256": fp.get("bag_rollup_sha256"),
                             **{k: frozen.get(k) for k in FREEZE_KEYS if k.endswith("sha256")}},
            "steps": [{"task": INGEST_ID, "result_json": str(ingest_result)},
                      *[{"task": DATALOADER_ID, "shape": run_shape(s), "label": s, "result_json": str(p)}
                        for s, p in sorted(dataloader_results.items())]],
            "route_comparison": route_comparison(dls), "media": dict(media) if media else None,
            "formal_perf": False,
            "perf_note": "正确性验收；route_comparison 只作诊断，性能结论按常驻 worker 吞吐口径在目标机采集",
            "timing": TIMING, "gates": checked, "lance_outputs": outputs, "primary_output": "ad_video_frames"}
