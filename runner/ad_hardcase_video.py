"""自动驾驶难例挖掘与视频按需取帧联合产线（pipeline_ad_hardcase_video）：S1 → S2 → S3。

- S1 = ``pipeline_ad_hardcase_nuscenes``（A–I，J 关闭），产出 ``hc_events``；
- S2 = 本模块 :func:`freeze_hardcase_video_requests`：``hc_events`` 按 sample_token 去重 → 每个 token 取
  当前 + 2 个历史 sample × 6 路相机（R1），在计时外冻结成 JSONL + 冻结记录；
- S3 = ``pipeline_ad_video_gop_dataloader``，各路线 / 各 runner 用 ``--request-file`` 复用同一份冻结清单。

:func:`cross_route_check` 把多次 S3 运行（B1/B2/SEQ/E × native/Ray）逐目标对拍：一次独立 oracle 顺序完整解码，
各路线每个 (batch_id, slot) 的状态与 RGB sha 都必须与 oracle 相同，结果写成长表 ``ad_hcv_target_matrix``。

S1 与 S3 分别计时、分别报告，不相加；S2 与对拍都在计时外。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from runner.ad_video_common import CAMERAS
from runner.ad_video_gop_dataloader import (FREEZE_KEYS, REQUEST_COLUMNS, TENSOR_PATHS, TIMING_BOUNDARY, _json_hash,
                                            _normalise_ingest_result, build_requests, normalise_requests,
                                            request_rollup, token_coverage, verify_frozen_input,
                                            write_request_manifest)

PIPELINE_ID = "pipeline_ad_hardcase_video"
HISTORY = 2
REQUEST_FILE = "ad_hcv_requests.jsonl"
FREEZE_FILE = "ad_hcv_request_freeze.json"
MATRIX_TABLE = "ad_hcv_target_matrix"
MATRIX_COLUMNS = ("run_label", "runner", "path", "batch_id", "slot", "requested_sample_token", "history_index",
                  "camera_id", "stream_id", "frame_seq_id", "status", "failure_code", "rgb_sha256",
                  "oracle_status", "oracle_rgb_sha256", "match")
B_ROUTES = ("b1", "b2", "seq")          # 开源 Lance BlobFile + PyAV 的路线
B_ROUTE_LANCE_VERSION = "8.0.1"         # 基线对照组固定 PyPI 版本（design §5.1）
TIMING = {
    "s1": "pipeline_ad_hardcase_nuscenes 自身的全链墙钟与分阶段墙钟（run_ad_hardcase.py metrics），单独报告",
    "s2": "计时外：hc_events 去重、请求生成、独立重算与冻结",
    "s3": TIMING_BOUNDARY,
    "compare": "计时外：独立 oracle 顺序完整解码与逐目标对拍",
    "sum_rule": "S1 与 S3 不相加，不报合并加速比；路线对比只在 S3、同机同线程档内",
}


def _unwrap(value: Mapping[str, Any], key: str) -> dict[str, Any]:
    if key in value:
        value = value[key]
    if "run_result" in value:
        value = value["run_result"]
    return dict(value)


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ============================================================================ S2：hc_events → 冻结请求
def hc_event_tokens(events_uri: str | Path) -> dict[str, Any]:
    """S2 去重：Daft 原生 distinct 取 hc_events 的 sample_token；同时给出事件身份指纹（与浮点列无关）。"""
    import daft
    import lance

    ds = lance.dataset(str(events_uri))
    ident = ds.to_table(columns=["sample_token", "ann_token"]).to_pylist()
    tokens = sorted(str(t) for t in daft.read_lance(str(events_uri)).select("sample_token").distinct()
                    .to_pydict()["sample_token"])
    return {"events_version": int(ds.version), "n_events": len(ident),
            "events_identity_sha256": _json_hash(ident), "n_tokens": len(tokens),
            "tokens_sha256": _json_hash({"sample_token": t} for t in tokens), "tokens": tokens}


def independent_requests(tables_dir: str | Path, frames_uri: str | Path, tokens: Iterable[str],
                         cameras: Iterable[str] = CAMERAS) -> tuple[dict[str, list[tuple]], dict[str, str]]:
    """不经 build_requests，按 nuScenes 官方 ``sample.prev`` 链 + 相机关键帧 sample_data 重算每个 token 的目标。

    返回 ``({token: [(history_index, camera_id, stream_id, frame_seq_id), ...按 slot 序]}, {不可建的 token: 原因})``。
    帧只按 ``sample_data_token`` 回查 frames 表，不用帧表的 sample_token 与时间排序。
    """
    import lance

    tdir = Path(tables_dir)

    def rows(name: str, cols: list[str]) -> list[dict[str, Any]]:
        return lance.dataset(str(tdir / f"{name}.lance")).to_table(columns=cols).to_pylist()

    prev = {r["token"]: r["prev"] for r in rows("sample", ["token", "prev"])}
    channel = {r["token"]: r["channel"] for r in rows("sensor", ["token", "channel"])}
    cs_channel = {r["token"]: channel.get(r["sensor_token"]) for r in rows("calibrated_sensor", ["token", "sensor_token"])}
    cams = list(cameras)
    keyframe: dict[tuple[str, str], str] = {}
    for r in rows("sample_data", ["token", "sample_token", "calibrated_sensor_token", "is_key_frame"]):
        ch = cs_channel.get(r["calibrated_sensor_token"])
        if r["is_key_frame"] and ch in cams:
            keyframe[(r["sample_token"], ch)] = r["token"]
    frames = lance.dataset(str(frames_uri)).to_table(
        columns=["sample_data_token", "camera_id", "stream_id", "frame_seq_id"]).to_pylist()
    by_sd = {r["sample_data_token"]: r for r in frames if r.get("sample_data_token")}
    expected: dict[str, list[tuple]] = {}
    dropped: dict[str, str] = {}
    for token in sorted({str(t) for t in tokens}):
        chain = [token]
        for _ in range(HISTORY):
            chain.append(prev.get(chain[-1]) or "")
        if token not in prev or any(not t for t in chain):
            dropped[token] = "missing_history"
            continue
        targets = []
        for h, tok in enumerate(chain):
            for cam in cams:
                sd = keyframe.get((tok, cam))
                frame = by_sd.get(sd) if sd else None
                if sd is None:
                    dropped[token] = "missing_camera"
                elif frame is None or frame["camera_id"] != cam:
                    dropped[token] = "frame_not_indexed"
                else:
                    targets.append((h, cam, str(frame["stream_id"]), int(frame["frame_seq_id"])))
        if token not in dropped:
            expected[token] = targets
    return expected, dropped


def request_gates(requests: list[dict[str, Any]], tokens: list[str], expected: Mapping[str, list[tuple]],
                  dropped: Mapping[str, str], cameras: Iterable[str] = CAMERAS) -> dict[str, Any]:
    """冻结清单的形状与内容门禁：每个可建 token 恰好一批、slot 连续、目标与独立重算逐个相同、不可建的逐个说明。"""
    cams = list(cameras)
    per_batch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in requests:
        per_batch[r["batch_id"]].append(r)
    batch_token = {b: {r["requested_sample_token"] for r in rs} for b, rs in per_batch.items()}
    got_tokens = [next(iter(t)) for t in batch_token.values() if len(t) == 1]
    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}
    gates["one_token_per_batch"] = all(len(t) == 1 for t in batch_token.values()) and \
        len(got_tokens) == len(set(got_tokens))
    gates["tokens_from_events"] = set(got_tokens) <= set(tokens)
    n_slots = (HISTORY + 1) * len(cams)
    shape_bad = []
    for b, rs in per_batch.items():
        want = [(s // len(cams), cams[s % len(cams)]) for s in range(n_slots)]
        got = [(int(r["history_index"]), r["camera_id"]) for r in sorted(rs, key=lambda r: int(r["slot"]))]
        if [int(r["slot"]) for r in rs] != list(range(n_slots)) or got != want or {r["shape"] for r in rs} != {"r1"}:
            shape_bad.append(b)
    gates["r1_shape"] = bool(per_batch) and not shape_bad
    details["shape_violations"] = shape_bad[:10]
    got_targets = {next(iter(batch_token[b])): [(int(r["history_index"]), r["camera_id"], r["target_stream_id"],
                                                 int(r["target_frame_seq_id"])) for r in rs]
                   for b, rs in per_batch.items() if len(batch_token[b]) == 1}
    diff = sorted(t for t in set(got_targets) | set(expected) if got_targets.get(t) != expected.get(t))
    gates["requests_match_independent"] = not diff
    details["independent_differences"] = diff[:10]
    # 每个 hc_events token 要么进清单，要么独立重算也确认建不出来（给出原因），不静默丢
    gates["token_coverage_explained"] = set(got_tokens) | set(dropped) == set(tokens) and \
        not (set(got_tokens) & set(dropped))
    details["dropped"] = dict(sorted(dropped.items()))
    gates["non_empty"] = bool(requests)
    return {"all_ok": all(gates.values()), "gates": gates, "details": details}


def _s1_facts(hc: Mapping[str, Any]) -> dict[str, Any]:
    fp = hc.get("fingerprints") or {}
    sm = hc.get("sensor_manifest") or {}
    scope = hc.get("scope") or {}
    return {"tier": scope.get("tier"), "scene_names_sha256": scope.get("scene_names_sha256"),
            "scope_frozen": bool(scope.get("frozen")), "input_fingerprint": fp.get("input_fingerprint"),
            "metadata_fingerprint": fp.get("metadata_fingerprint"),
            "sensor_manifest_fingerprint": fp.get("sensor_manifest_fingerprint"),
            "sensor_manifest_formal": bool(sm.get("formal")) and sm.get("n_missing") == 0 and bool(sm.get("verified")),
            "model_chain": bool(hc.get("model_chain")), "image_scope": hc.get("image_scope"),
            "stages_run": list(hc.get("stages_run") or [])}


def freeze_hardcase_video_requests(hardcase_result: Mapping[str, Any], ingest_result: Mapping[str, Any],
                                   tables_dir: str | Path, out_dir: str | Path, *,
                                   stream_root: str | Path | None = None,
                                   cameras: Iterable[str] = CAMERAS) -> dict[str, Any]:
    """S2（计时外）：核对 S1 / 视频入湖同源 → 去重 token → R1 请求 → 独立重算 → 冻结 JSONL 与冻结记录。"""
    hc = _unwrap(hardcase_result, "pipeline_ad_hardcase_nuscenes")
    ingest = _normalise_ingest_result(ingest_result)
    frozen = ingest.get("frozen_output") or {}
    frames_uri, streams_uri = frozen["frames_uri"], frozen["streams_uri"]
    video = verify_frozen_input(frames_uri, streams_uri, frozen, stream_root or frozen.get("stream_root"))
    s1 = _s1_facts(hc)
    events_uri = (hc.get("lance_outputs") or {}).get("hc_events")
    if hc.get("status") != "ok" or not events_uri:
        raise ValueError("S1 run_result 不是成功的 pipeline_ad_hardcase_nuscenes 结果（缺 hc_events）")
    ev = hc_event_tokens(events_uri)
    tokens = ev.pop("tokens")
    tables_manifest = load_json(Path(tables_dir) / "_manifest.json")
    ingest_fp = ingest.get("fingerprints") or {}
    cams = list(cameras)
    requests = normalise_requests(build_requests(frames_uri, shape="r1", cameras=cams, sample_tokens=tokens))
    expected, dropped = independent_requests(tables_dir, frames_uri, tokens, cams)
    checked = request_gates(requests, tokens, expected, dropped, cams)
    gates, details = checked["gates"], checked["details"]
    # S1 与视频入湖必须出自同一份 nuScenes 元数据与同一个 scene 分档
    gates["same_metadata"] = s1["metadata_fingerprint"] is not None and \
        s1["metadata_fingerprint"] == ingest_fp.get("metadata_fingerprint") == tables_manifest.get("fingerprint")
    gates["same_scene_scope"] = s1["scene_names_sha256"] is not None and \
        s1["scene_names_sha256"] == (ingest.get("scope") or {}).get("scene_names_sha256")
    gates["s1_formal_input"] = s1["scope_frozen"] and s1["sensor_manifest_formal"]
    gates["s1_j_disabled"] = s1["image_scope"] == "none" and "j_camera" not in s1["stages_run"]
    gates["video_input_frozen"] = bool(video.get("verified")) and bool(ingest.get("formal"))
    details["s1_image_scope"] = s1["image_scope"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    req_sha = write_request_manifest(requests, out / REQUEST_FILE)
    freeze = {"pipeline_id": PIPELINE_ID, "stage": "S2", "shape": "r1", "history": HISTORY, "cameras": cams,
              "request_file": REQUEST_FILE, "request_rollup_sha256": req_sha,
              "n_batches": len({r["batch_id"] for r in requests}), "n_targets": len(requests),
              "token_coverage": token_coverage(requests, tokens),
              "s1": {**s1, **ev}, "video_input": {**{k: video[k] for k in FREEZE_KEYS},
                                                  "metadata_fingerprint": ingest_fp.get("metadata_fingerprint"),
                                                  "bag_rollup_sha256": ingest_fp.get("bag_rollup_sha256"),
                                                  "tier": (ingest.get("scope") or {}).get("tier")},
              "sources": {"hardcase_events_uri": str(events_uri), "frames_uri": str(frames_uri),
                          "streams_uri": str(streams_uri), "tables_dir": str(tables_dir)},
              "timing": TIMING["s2"],
              "gates": {"all_ok": all(gates.values()), "gates": gates, "details": details}}
    (out / FREEZE_FILE).write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    return freeze


def load_frozen_requests(freeze: Mapping[str, Any], freeze_dir: str | Path) -> list[dict[str, Any]]:
    """读冻结 JSONL 并复核 rollup；文件被改过直接拒绝。"""
    path = Path(freeze_dir) / freeze["request_file"]
    rows = normalise_requests(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if request_rollup(rows) != freeze["request_rollup_sha256"]:
        raise ValueError(f"{path} 的内容 rollup 与冻结记录不符，拒绝使用")
    return rows


# ============================================================================ S1 门禁（A–I，J=off）
S1_PIPELINE_ID = "pipeline_ad_hardcase_nuscenes"
_REPO = Path(__file__).resolve().parents[1]


def s1_contract_j_off(golden: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """联合产线的 S1 合同：原 pipeline_ad_hardcase_nuscenes 合同去掉联合合同 ``s1_j_off`` 显式列出的 J 项。

    原合同本身不改；去掉哪些项只来自配置，不在代码里猜。"""
    golden = golden or load_json(_REPO / "configs" / "golden_acceptance.json")
    pipes = golden["pipelines"]
    spec = pipes[PIPELINE_ID]["s1_j_off"]
    c = {**(golden.get("defaults") or {}), **pipes[spec["base"]], "pipeline_id": spec["base"]}
    c["required_stages"] = [x for x in c.get("required_stages") or [] if x not in spec["drop_stages"]]
    c["hardcase_required_columns"] = {t: cols for t, cols in (c.get("hardcase_required_columns") or {}).items()
                                      if t not in spec["drop_required_columns"]}
    c["required_fingerprints"] = [x for x in c.get("required_fingerprints") or []
                                  if x not in spec.get("drop_required_fingerprints", [])]
    for k in spec["drop_keys"]:
        c.pop(k, None)
    return c


def s1_gates(hardcase_result: Mapping[str, Any] | None, oracle_report: Mapping[str, Any] | None,
             freeze: Mapping[str, Any], *, root: str | None = None) -> dict[str, Any]:
    """S1 正确性：A–I 按原合同（去 J 项）重跑 golden、J 确实关闭、devkit oracle 通过且核的是这一次 S1、
    事件指纹与 S2 冻结时相同、S2 同源门禁通过。任一缺失即不过。"""
    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}
    fz = freeze.get("s1") or {}
    s2 = (freeze.get("gates") or {}).get("gates") or {}
    gates["s2_same_source"] = all(bool(s2.get(k)) for k in ("same_metadata", "same_scene_scope", "s1_formal_input",
                                                             "video_input_frozen", "requests_match_independent"))
    if hardcase_result is None or oracle_report is None:
        details["missing"] = [n for n, v in (("hardcase_result", hardcase_result), ("oracle_report", oracle_report))
                              if v is None]
        for k in ("s1_a_to_i_golden", "s1_j_off", "s1_devkit_oracle", "s1_oracle_same_run", "s1_events_match_freeze"):
            gates[k] = False
        return {"gates": gates, "details": details}
    from runner.golden_acceptance import check_golden
    from runner.golden_extract import extract_observed

    hc = _unwrap(hardcase_result, S1_PIPELINE_ID)
    contract = s1_contract_j_off()
    errs = check_golden(contract, extract_observed(hc, contract, root=root))
    gates["s1_a_to_i_golden"] = not errs
    details["s1_a_to_i_errors"] = errs[:20]
    gates["s1_j_off"] = hc.get("image_scope") == "none" and "j_camera" not in (hc.get("stages_run") or []) and \
        "hc_camera_frames" not in (hc.get("lance_outputs") or {})
    checks = oracle_report.get("checks") or {}
    gates["s1_devkit_oracle"] = bool(oracle_report.get("passed")) and bool(checks) and \
        all(c.get("passed") and c.get("mismatches") == 0 for c in checks.values()) and \
        oracle_report.get("tier") == (hc.get("scope") or {}).get("tier")
    details["s1_devkit_checks"] = {n: {"checked": c.get("checked"), "mismatches": c.get("mismatches")}
                                   for n, c in checks.items()}
    run = oracle_report.get("s1_run") or {}
    events_uri = (hc.get("lance_outputs") or {}).get("hc_events")
    ev = hc_event_tokens(events_uri)
    gates["s1_oracle_same_run"] = bool(run) and run.get("hc_events_uri") == events_uri and \
        run.get("input_fingerprint") == (hc.get("fingerprints") or {}).get("input_fingerprint") and \
        run.get("hc_events_identity_sha256") == ev["events_identity_sha256"] and run.get("image_scope") == "none"
    gates["s1_events_match_freeze"] = ev["tokens_sha256"] == fz.get("tokens_sha256") and \
        ev["events_identity_sha256"] == fz.get("events_identity_sha256") and \
        (hc.get("fingerprints") or {}).get("input_fingerprint") == fz.get("input_fingerprint") and \
        (hc.get("fingerprints") or {}).get("metadata_fingerprint") == fz.get("metadata_fingerprint")
    return {"gates": gates, "details": details}


# ============================================================================ 跨路线逐目标对拍
def _run_facts(label: str, rr: Mapping[str, Any]) -> dict[str, Any]:
    ex = rr.get("exec_config") or {}
    pm = rr.get("path_metrics") or {}
    return {"label": label, "runner": ex.get("daft_runner"), "paths": list((rr.get("scope") or {}).get("paths") or []),
            "formal": bool(rr.get("formal")), "gates_all_ok": bool((rr.get("gates") or {}).get("all_ok")),
            "media_engine_generation": rr.get("media_engine_generation"),
            "thread_tier": ex.get("thread_tier"), "decode_threads": ex.get("decode_threads"),
            "udf_lifecycle": ex.get("udf_lifecycle"), "lance_version": ex.get("lance_version"),
            "request_rollup_sha256": rr.get("request_rollup_sha256"),
            "input_fingerprint": (rr.get("fingerprints") or {}).get("input_fingerprint"),
            "exec_config": {k: ex.get(k) for k in ("runner", "ray_num_cpus", "partitions", "udf_concurrency",
                                                   "udf_use_process", "udf_batch_size", "decode_threads",
                                                   "batches_per_query", "daft_version", "pyav_version",
                                                   "lance_version", "thread_tier")},
            # 诊断：s10 不出性能结论
            "batch_wall_s_p50": {p: (pm.get(p) or {}).get("batch_wall_s_p50") for p in pm},
            "decoded_frames": {p: (pm.get(p) or {}).get("decoded_frames") for p in pm}}


def cross_route_check(freeze: Mapping[str, Any], freeze_dir: str | Path, runs: list[tuple[str, Mapping[str, Any]]], *,
                      require_paths: Iterable[str] = ("b1", "b2", "e", "seq"),
                      require_runners: Iterable[str] = ("native", "ray"),
                      b_lance_version: str = B_ROUTE_LANCE_VERSION,
                      hardcase_result: Mapping[str, Any] | None = None,
                      s1_oracle_report: Mapping[str, Any] | None = None,
                      root: str | None = None,
                      out_dir: str | Path | None = None, return_matrix: bool = False) -> Any:
    """对同一份冻结清单的多次 S3 运行逐目标对拍，返回联合 run_result（out_dir 给出时落 matrix 表）。

    ``return_matrix=True`` 时返回 ``(run_result, 本次重算的 matrix 行)``，供 golden 与落盘 matrix 逐键核对。

    不信任各运行自报的 gates：用冻结清单建一次独立 oracle（从 stream.bin 顺序完整解码），对每次运行从落盘表
    重算 dataloader 门禁，再把每个 (运行, 路线, batch_id, slot) 与 oracle 逐个比较。
    """
    import lance
    from runner.ad_video_gop_dataloader import dataloader_gates
    from runner.ad_video_oracle import IndependentOracle

    if not runs:
        raise ValueError("至少需要一次 S3 运行")
    requests = load_frozen_requests(freeze, freeze_dir)
    keys = [(r["batch_id"], int(r["slot"])) for r in requests]
    req_by_key = {(r["batch_id"], int(r["slot"])): r for r in requests}
    rrs = [(label, _unwrap(rr, "pipeline_ad_video_gop_dataloader")) for label, rr in runs]
    facts = [_run_facts(label, rr) for label, rr in rrs]
    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}
    gates["request_freeze"] = bool((freeze.get("gates") or {}).get("all_ok"))
    gates["runs_formal"] = all(f["formal"] and f["gates_all_ok"] for f in facts)
    gates["runs_same_requests"] = all(f["request_rollup_sha256"] == freeze["request_rollup_sha256"] for f in facts)
    gates["runs_same_input"] = all(all(str(rr["frozen_input"].get(k)) == str(freeze["video_input"].get(k))
                                       for k in FREEZE_KEYS) for _, rr in rrs) and \
        len({f["input_fingerprint"] for f in facts}) == 1
    tiers = sorted({str(f["thread_tier"]) for f in facts})
    gates["single_thread_tier"] = len(tiers) == 1 and tiers[0] != "None"
    gates["timing_caliber_cold_e2e"] = all(f["udf_lifecycle"] == "per_query_window_cold" for f in facts)
    # 对照组 B1/B2/SEQ 必须跑在开源 Lance 上，E 只能出自正式基线引擎
    bad_b = [f["label"] for f in facts if set(f["paths"]) & set(B_ROUTES) and f["lance_version"] != b_lance_version]
    gates["b_routes_open_source_lance"] = not bad_b
    bad_e = [f["label"] for f in facts if "e" in f["paths"] and f["media_engine_generation"] != "current"]
    gates["e_route_current_engine"] = not bad_e
    details.update({"thread_tiers": tiers, "b_route_wrong_lance": bad_b, "e_route_not_current": bad_e})
    seen_pairs = {(f["runner"], p) for f in facts for p in f["paths"]}
    want_pairs = {(r, p) for r in require_runners for p in require_paths}
    gates["required_routes_present"] = want_pairs <= seen_pairs
    details["missing_routes"] = sorted(want_pairs - seen_pairs)
    dup_pairs = [pr for pr in seen_pairs if sum(pr[1] in f["paths"] and f["runner"] == pr[0] for f in facts) > 1]
    gates["routes_unique"] = not dup_pairs
    details["duplicate_routes"] = sorted(dup_pairs)
    s1_check = s1_gates(hardcase_result, s1_oracle_report, freeze, root=root)   # 缺 S1 结果或 oracle 报告即不过
    gates.update(s1_check["gates"])
    details["s1"] = s1_check["details"]

    frozen0 = rrs[0][1]["frozen_input"]
    oracle = IndependentOracle(frozen0["frames_uri"], frozen0["streams_uri"], requests, frozen0.get("stream_root"))
    oracle.decode()
    gates["oracle_request_integrity"] = not oracle.problems
    details["oracle_problems"] = oracle.problems[:10]
    want = {(r["batch_id"], int(r["slot"])): r for r in oracle.oracle_rows()}

    recheck: dict[str, Any] = {}
    matrix: list[dict[str, Any]] = []
    by_route: dict[str, dict[str, int]] = {}
    diffs: list[list[Any]] = []
    for (label, rr), f in zip(rrs, facts):
        out = Path(rr["lance_outputs"]["ad_video_requests"]).parent
        run_facts = {"paths": f["paths"], "path_metrics": rr.get("path_metrics") or {},
                     "rounds_consistent": rr.get("rounds_consistent"), "timing_boundary": rr.get("timing_boundary"),
                     "exec_config": rr.get("exec_config") or {}}
        g = dataloader_gates(out, rr["frozen_input"]["frames_uri"], rr["frozen_input"]["streams_uri"],
                             rr["frozen_input"], run_facts, oracle=oracle, stream_root=rr["frozen_input"].get("stream_root"))
        recheck[label] = {"all_ok": g["all_ok"], "failed": sorted(k for k, v in g["gates"].items() if not v)}
        version = (rr.get("lance_output_versions") or {}).get("ad_video_target_results")
        ds = lance.dataset(rr["lance_outputs"]["ad_video_target_results"], version=version)
        got = ds.to_table(columns=["path", "batch_id", "slot", "status", "failure_code", "rgb_sha256"]).to_pylist()
        per_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in got:
            per_path[str(r["path"])].append(r)
        for path in f["paths"]:
            rows = per_path.get(path, [])
            route = f"{f['runner']}:{path}"
            got_keys = [(r["batch_id"], int(r["slot"])) for r in rows]
            n_match = 0
            for r in rows:
                k = (r["batch_id"], int(r["slot"]))
                o = want.get(k) or {}
                req = req_by_key.get(k) or {}
                match = r["status"] == "ok" and o.get("status") == "ok" and r["rgb_sha256"] is not None and \
                    r["rgb_sha256"] == o.get("rgb_sha256")
                n_match += match
                if not match and len(diffs) < 20:
                    diffs.append([label, path, k[0], k[1]])
                matrix.append({"run_label": label, "runner": f["runner"], "path": path, "batch_id": k[0], "slot": k[1],
                               "requested_sample_token": req.get("requested_sample_token"),
                               "history_index": req.get("history_index"), "camera_id": req.get("camera_id"),
                               "stream_id": req.get("target_stream_id"), "frame_seq_id": req.get("target_frame_seq_id"),
                               "status": r["status"], "failure_code": r["failure_code"], "rgb_sha256": r["rgb_sha256"],
                               "oracle_status": o.get("status"), "oracle_rgb_sha256": o.get("rgb_sha256"),
                               "match": bool(match)})
            by_route[route] = {"targets": len(rows), "identical_to_oracle": n_match,
                               "order_matches_requests": got_keys == keys}
    gates["oracle_recheck"] = all(v["all_ok"] for v in recheck.values())
    gates["targets_match_oracle_all_routes"] = bool(by_route) and all(
        v["targets"] == len(keys) and v["identical_to_oracle"] == len(keys) and v["order_matches_requests"]
        for v in by_route.values())
    # 路线之间逐目标两两相同（经 oracle 传递之外再直接比一次，防 oracle 本身为空时假通过）
    route_sha: dict[str, dict[tuple[str, int], Any]] = defaultdict(dict)
    for m in matrix:
        route_sha[f"{m['run_label']}:{m['path']}"][(m["batch_id"], m["slot"])] = (m["status"], m["rgb_sha256"])
    ref = next(iter(route_sha.values()), {})
    gates["routes_identical"] = bool(ref) and all(v == ref for v in route_sha.values()) and \
        all(s == "ok" and sha for s, sha in ref.values())
    details.update({"oracle_recheck": recheck, "differences": diffs})

    all_ok = all(gates.values())
    s1 = freeze["s1"]
    fingerprints = {"request_rollup_sha256": freeze["request_rollup_sha256"], "hc_tokens_sha256": s1["tokens_sha256"],
                    "hc_events_identity_sha256": s1["events_identity_sha256"],
                    "s1_input_fingerprint": s1["input_fingerprint"],
                    **{k: freeze["video_input"][k] for k in FREEZE_KEYS if k.endswith("sha256")}}
    fingerprints["input_fingerprint"] = _json_hash([fingerprints])
    result = {"status": "ok", "formal": all_ok, "pipeline_id": PIPELINE_ID,
              "scope": {"s1_tier": s1["tier"], "video_tier": freeze["video_input"].get("tier"),
                        "n_events": s1["n_events"], "n_tokens": s1["n_tokens"],
                        "n_batches": freeze["n_batches"], "n_targets": freeze["n_targets"], "shape": freeze["shape"],
                        "history": freeze["history"], "cameras": freeze["cameras"],
                        "routes": sorted(by_route), "thread_tier": tiers[0] if len(tiers) == 1 else tiers},
              "request_freeze": {k: freeze[k] for k in ("request_file", "request_rollup_sha256", "n_batches",
                                                        "n_targets", "token_coverage", "gates")},
              "s1": s1, "video_input": freeze["video_input"], "runs": facts,
              "cross_route": {"by_route": by_route, "targets_compared": sum(v["targets"] for v in by_route.values()),
                              "targets_identical": sum(v["identical_to_oracle"] for v in by_route.values())},
              "gates": {"all_ok": all_ok, "gates": gates, "details": details},
              "fingerprints": fingerprints, "timing_boundary": TIMING,
              "formal_perf": False,
              "perf_note": "mini s10 只作打通与正确性；正式基线为 trainval s100，在 950/9654 按设计文档 §5 配置采集",
              "primary_output": MATRIX_TABLE}
    if out_dir is not None:
        _write_matrix(matrix, Path(out_dir) / f"{MATRIX_TABLE}.lance")
        uri = str(Path(out_dir) / f"{MATRIX_TABLE}.lance")
        result["lance_outputs"] = {MATRIX_TABLE: uri}
        result["lance_output_versions"] = {MATRIX_TABLE: lance.dataset(uri).version}
    return (result, matrix) if return_matrix else result


def _write_matrix(rows: list[dict[str, Any]], uri: Path) -> None:
    import lance
    import pyarrow as pa

    schema = pa.schema([(c, pa.bool_() if c == "match" else pa.int64() if c in ("slot", "history_index", "frame_seq_id")
                         else pa.string()) for c in MATRIX_COLUMNS])
    tbl = pa.Table.from_pylist([{c: r.get(c) for c in MATRIX_COLUMNS} for r in rows], schema=schema)
    lance.write_dataset(tbl, str(uri), mode="overwrite")


MATRIX_KEY = ("runner", "path", "batch_id", "slot")
MATRIX_BOUND = tuple(c for c in MATRIX_COLUMNS if c not in MATRIX_KEY)   # 键以外的全部列


def _matrix_index(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[tuple, tuple], int]:
    idx: dict[tuple, tuple] = {}
    dup = 0
    for r in rows:
        k = tuple(str(r[c]) if c != "slot" else int(r[c]) for c in MATRIX_KEY)
        dup += k in idx
        idx[k] = tuple(r.get(c) for c in MATRIX_BOUND)
    return idx, dup


def matrix_facts(uri: str | Path, version: int | None, n_targets: int, routes: Iterable[str],
                 recomputed: Iterable[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """golden 用：从 matrix 表重算每条路线的目标数与一致数，不信任 run_result 的汇总。

    给出 ``recomputed``（本次从 S3 落盘结果 + 独立 oracle 重算的 matrix 行）时，落盘表必须与之按
    (runner, path, batch_id, slot) 逐键、键以外的全部 MATRIX_COLUMNS 列逐列相同，多键、缺键、重复键都不过；
    否则把某行的两个 sha 同时改成同一个错值、或改坏目标身份列（camera_id / frame_seq_id …），只看“同行相等”会被放过。
    """
    import lance

    rows = lance.dataset(str(uri), version=version).to_table(columns=list(MATRIX_COLUMNS)).to_pylist()
    bound: dict[str, Any] = {"checked": recomputed is not None, "columns": list(MATRIX_BOUND)}
    if recomputed is not None:
        stored, dup_s = _matrix_index(rows)
        fresh, dup_f = _matrix_index(recomputed)
        diff = sorted((k for k in set(stored) | set(fresh) if stored.get(k) != fresh.get(k)), key=str)
        bound.update({"ok": not diff and not dup_s and not dup_f and bool(fresh), "n_stored": len(rows),
                      "n_recomputed": len(fresh), "duplicates": dup_s, "differences": [list(k) for k in diff[:10]]})
    per: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        per[f"{r['runner']}:{r['path']}"].append(r)
    ok = {route: sum(r["status"] == "ok" and r["oracle_status"] == "ok" and r["rgb_sha256"] is not None and
                     r["rgb_sha256"] == r["oracle_rgb_sha256"] for r in rs) for route, rs in per.items()}
    want = set(routes)
    return {"routes": sorted(per), "missing_routes": sorted(want - set(per)),
            "all_match": bool(per) and all(len(rs) == n_targets and ok[route] == n_targets
                                           for route, rs in per.items()),
            "unique_keys": all(len({(r["batch_id"], r["slot"]) for r in rs}) == len(rs) for rs in per.values()),
            "per_route": {route: {"targets": len(rs), "identical_to_oracle": ok[route]} for route, rs in per.items()},
            "bound_to_recheck": bound}


__all__ = ["PIPELINE_ID", "REQUEST_FILE", "FREEZE_FILE", "MATRIX_TABLE", "MATRIX_COLUMNS", "REQUEST_COLUMNS",
           "TENSOR_PATHS", "hc_event_tokens", "independent_requests", "request_gates",
           "freeze_hardcase_video_requests", "load_frozen_requests", "cross_route_check", "matrix_facts"]
