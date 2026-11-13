"""难例挖掘 I 的独立候选（pipeline_ad_hardcase_query@v1，实验，默认不进正式矩阵）。

读 pipeline_ad_hardcase_core@v1（A–H + J，不跑 I）已落盘的产出，只做 I：场景统计、回归集 clip（anti_join 增量 +
checkpoint）、（有模型链时）向量索引 + Top-K 检索。不重复挖掘；查询逻辑复用 v1 的 runner.ad_hardcase._i_query，
只把源表映射到核心产出（只读）。

只读保证：
- 输出目录必须是新路径，不得与核心产出目录相同或互相嵌套；
- 建索引会给 Lance 表加版本，所以先把 hc_event_embeddings 复制到本输出目录，在副本上建索引；复制耗时与字节数单独记录；
- 运行前后逐表核对源表的 Lance 版本与内容身份（行数 + 键列 sha），变了即失败。
checkpoint 只在回归集写成功后追加（_i_query 原样逻辑）；写失败时 checkpoint 不前推。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

QUERY_PIPELINE_ID = "pipeline_ad_hardcase_query"
# 只读源表与键列（内容身份）；hc_event_embeddings 另行复制，不在原表上建索引
SOURCE_TABLES = {"hc_events": "ann_token", "hc_candidates": "ann_token", "hc_sensor_records": "file_path"}
MODEL_SOURCE_TABLES = {"hc_event_descriptions": "ann_token", "hc_event_embeddings": "ann_token"}
QUERY_OUTPUTS = ("hc_scene_stats", "hc_regression_clips")
MODEL_QUERY_OUTPUTS = ("hc_query_results",)


class HardcaseQueryInputError(ValueError):
    """来源不合格：不是核心候选的成功产出、缺表、路径碰撞等。"""


def _identity(uri: str, key: str) -> dict[str, Any]:
    import lance
    ds = lance.dataset(uri)
    keys = sorted(str(x) for x in ds.to_table(columns=[key]).column(key).to_pylist())
    return {"version": ds.version, "rows": len(keys),
            "key_sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()}


def _inside(a: Path, b: Path) -> bool:
    try:
        a.relative_to(b)
        return True
    except ValueError:
        return False


def load_core_result(path: str | Path) -> dict[str, Any]:
    from runner.ad_hardcase import CORE_PIPELINE_ID
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rr = raw.get(CORE_PIPELINE_ID) or raw.get("run_result") or raw
    if rr.get("pipeline_id") != CORE_PIPELINE_ID or rr.get("stage_i_run") is not False:
        raise HardcaseQueryInputError(f"来源不是 {CORE_PIPELINE_ID} 的结果（I 已 inline 跑过的 v1 结果不能再接独立 I）")
    if rr.get("status") != "ok":
        raise HardcaseQueryInputError("来源核心运行不是 status=ok")
    return rr


def run_ad_hardcase_query(core_result: str | Path, tables_dir: str | Path, out_dir: str | Path, *,
                          checkpoint_uri: str | None = None, scope_config: str | Path | None = None) -> dict[str, Any]:
    import lance

    from runner.ad_hardcase import HardcaseParams, _Ctx, _i_query, _Meter
    rr = load_core_result(core_result)
    outputs = rr.get("lance_outputs") or {}
    model_chain = bool(rr.get("model_chain"))
    want = dict(SOURCE_TABLES, **(MODEL_SOURCE_TABLES if model_chain else {}))
    missing = [t for t in want if not outputs.get(t) or not Path(outputs[t]).exists()]
    if missing:
        raise HardcaseQueryInputError(f"核心产出缺表：{missing}")
    src_dir = Path(outputs["hc_events"]).resolve().parent
    out = Path(out_dir).resolve()
    if out == src_dir or _inside(out, src_dir) or _inside(src_dir, out):
        raise HardcaseQueryInputError(f"输出目录 {out} 与核心产出目录 {src_dir} 相同或互相嵌套，拒绝（不覆写源产物）")
    if out.exists() and any(out.iterdir()):
        raise HardcaseQueryInputError(f"输出目录 {out} 非空；请给新路径")
    if checkpoint_uri is not None and _inside(Path(checkpoint_uri).resolve(), src_dir):
        raise HardcaseQueryInputError("checkpoint 不得放在核心产出目录内")
    out.mkdir(parents=True, exist_ok=True)
    before = {t: _identity(outputs[t], k) for t, k in want.items()}

    # ---- 准备（计时外记录）：embeddings 复制到本目录，在副本上建索引 ----
    prep: dict[str, Any] = {"copied_tables": {}}
    sources = {t: outputs[t] for t in want if t != "hc_event_embeddings"}
    counts = {t: before[t]["rows"] for t in want}
    if model_chain:
        t0 = time.perf_counter()
        dst = out / "hc_event_embeddings.lance"
        lance.write_dataset(lance.dataset(outputs["hc_event_embeddings"]).to_table(), str(dst), mode="create")
        nbytes = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
        prep["copied_tables"]["hc_event_embeddings"] = {"seconds": round(time.perf_counter() - t0, 6), "bytes": nbytes,
                                                        "rows": counts["hc_event_embeddings"],
                                                        "reason": "建向量索引会给表加版本，只在副本上建，源表只读"}
    params = HardcaseParams(**{k: _tuplify(v) for k, v in (rr.get("params") or {}).items()})
    tdir = Path(tables_dir)
    ctx = _Ctx(tables_dir=tdir, out_dir=out, nusc_root="", manifest_jsonl=tdir / "_unused.jsonl", partitions=None,
               params=params, meter=_Meter(), scene_tokens=list(_scope_tokens(tdir, rr, scope_config)),
               source_tables=sources)
    ctx.counts.update(counts)
    from runner.ad_hardcase import _uri
    ckpt = checkpoint_uri or _uri(ctx, "clip_checkpoint")
    t0 = time.perf_counter()
    _i_query(ctx, model_chain=model_chain, checkpoint_uri=checkpoint_uri)
    query_s = time.perf_counter() - t0
    after = {t: _identity(outputs[t], k) for t, k in want.items()}
    uris = {t: str(out / f"{t}.lance") for t in QUERY_OUTPUTS + (MODEL_QUERY_OUTPUTS if model_chain else ())}
    run_result = {
        "pipeline_id": QUERY_PIPELINE_ID, "candidate": True, "formal": False,
        "formal_blockers": ["candidate_contract_unapproved"],
        "model_chain": model_chain,
        "source": {"pipeline_id": rr.get("pipeline_id"), "input_fingerprint": (rr.get("fingerprints") or {}).get("input_fingerprint"),
                   "source_dir": str(src_dir), "tables": before, "tables_after": after,
                   "unchanged": before == after},
        "scope": {"n_scenes": len(ctx.scene_tokens), "tier": (rr.get("scope") or {}).get("tier")},
        "params": rr.get("params"),
        "clip_checkpoint_preexisting": bool(ctx.extra.get("clip_checkpoint_preexisting")),
        "checkpoint_uri": ckpt,
        "prep": prep, "query_s": round(query_s, 6), "phase_s": dict(ctx.extra.get("i_phase_s") or {}),
        "vector_index": ctx.extra.get("vector_index"), "tag_filter_matches": ctx.extra.get("tag_filter_matches"),
        "lance_outputs": uris, "primary_output": "hc_regression_clips",
        "fingerprints": {"input_fingerprint": hashlib.sha256(json.dumps(
            {"core": (rr.get("fingerprints") or {}).get("input_fingerprint"), "source": before,
             "params": rr.get("params")}, sort_keys=True, default=str).encode()).hexdigest()},
        "timing_note": "query_s = I 全部（场景统计 + 回归集与 checkpoint + 索引 + 检索）；embeddings 复制在 prep 单独记录；"
                       "与核心候选的 A–H 耗时分开报告，不相加成 v1 对比",
    }
    run_result["gates"] = query_gates(run_result)
    run_result["status"] = "ok" if all(run_result["gates"].values()) else "failed"
    return run_result


def _tuplify(v: Any) -> Any:
    """JSON 回读的 list → HardcaseParams 期望的（嵌套）tuple。"""
    return tuple(_tuplify(x) for x in v) if isinstance(v, list) else v


def _scope_tokens(tables_dir: Path, rr: Mapping[str, Any], scope_config: str | Path | None = None) -> list[str]:
    """核心结果冻结的 scene 范围：用已提交分档清单重新解析，并核对与核心结果的 names_sha256 一致。"""
    from runner.ad_hardcase import DEFAULT_SCOPE_CONFIG, load_tier, resolve_scene_tokens
    scope = rr.get("scope") or {}
    manifest = tables_dir / "_manifest.json"
    if not manifest.exists():
        raise HardcaseQueryInputError(f"缺 nuScenes 表集清单 {manifest}")
    version = json.loads(manifest.read_text(encoding="utf-8")).get("version")
    spec = load_tier(scope_config or DEFAULT_SCOPE_CONFIG, version, scope.get("tier"))
    if spec["names_sha256"] != scope.get("scene_names_sha256"):
        raise HardcaseQueryInputError("tables_dir 的分档清单与核心结果冻结的 scene 范围不一致")
    return resolve_scene_tokens(tables_dir, spec["names"])


def query_gates(run_result: Mapping[str, Any]) -> dict[str, bool]:
    """从落盘表重算（不信任 run_result 自报计数）：源表未变、回归集 ⊆ 事件且（新 checkpoint 时）覆盖全部事件、
    每条 clip 有传感器记录、场景统计覆盖范围、检索名次完整且命中 ⊆ 事件、checkpoint ⊇ 本次回归集。"""
    import lance
    src = run_result.get("source") or {}
    outs = run_result.get("lance_outputs") or {}
    tables = src.get("tables") or {}
    gates = {"source_unchanged": bool(src.get("unchanged"))}
    try:
        ev_uri = str(Path(src["source_dir"]) / "hc_events.lance")
        ev = set(lance.dataset(ev_uri).to_table(columns=["ann_token"]).column("ann_token").to_pylist())
        gates["source_events_identity"] = _identity(ev_uri, "ann_token") == (tables.get("hc_events") or {}) \
            if tables.get("hc_events") else False
        cl = lance.dataset(outs["hc_regression_clips"]).to_table(columns=["ann_token", "sensor_records"]).to_pydict()
        fresh = not run_result.get("clip_checkpoint_preexisting")
        gates["clips_ok"] = bool(len(cl["ann_token"]) == len(set(cl["ann_token"])) and set(cl["ann_token"]) <= ev
                                 and (set(cl["ann_token"]) == ev if fresh else True)
                                 and all(x for x in cl["sensor_records"]))
        ck = Path(run_result.get("checkpoint_uri") or "")
        ck_keys = set(lance.dataset(str(ck)).to_table(columns=["ann_token"]).column("ann_token").to_pylist()) \
            if ck.exists() else set()
        gates["checkpoint_covers_clips"] = set(cl["ann_token"]) <= ck_keys
        ss = lance.dataset(outs["hc_scene_stats"]).to_table(columns=["scene_token"]).column("scene_token").to_pylist()
        gates["scene_stats_cover_scope"] = len(ss) == len(set(ss)) == int((run_result.get("scope") or {}).get("n_scenes") or -1)
        if run_result.get("model_chain"):
            q = lance.dataset(outs["hc_query_results"]).to_table(columns=["query_name", "rank", "ann_token"]).to_pydict()
            params = run_result.get("params") or {}
            k = int(params.get("topk") or 0)
            ok = set(q["ann_token"]) <= ev
            for name in [x[0] for x in (params.get("queries") or [])]:
                ranks = sorted(r for n, r in zip(q["query_name"], q["rank"]) if n == name)
                ok = ok and ranks == list(range(1, min(k, len(ev)) + 1))
            gates["query_results_ok"] = bool(ok)
            gates["index_on_copy"] = Path(outs["hc_query_results"]).parent.joinpath("hc_event_embeddings.lance").exists()
    except Exception:  # noqa: BLE001 — 任何回读失败都是门禁失败，不吞成通过
        gates["readable"] = False
        return gates
    gates["readable"] = True
    return gates
