#!/usr/bin/env python3
"""跑一条两层 PDF pipeline → 6 张 Lance 表（深度 Golden 合同）。

合同：docs/ops/EXTENDED_PIPELINES.md。产 media_objects / pdf_pages / pdf_blocks /
pdf_tables / pdf_chunks / pdf_failures，并写 golden run_result（供 check_golden_acceptance.py --result-json）。

用法（benchmark主机）::

    python scripts/pipelines/run_two_layer_pdf.py \\
        --manifest $DE/fixtures/media/pdf_manifest.jsonl \\
        --out-dir  $OUT/two_layer/pdf \\
        --result-json $OUT/pdf_deep_result.json

manifest 每行 JSON：{"sample_id"|"source_id": <冻结稳定键>, "file_path": <PDF 路径>}。
缺 tesseract/poppler 时扫描件页 honest skip（ocr_status=unavailable → text_source=none → 失败路由），
不崩、不伪造。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _read_manifest(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):   # 跳注释/空行(与 pdf_fixture_registry 一致)
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="run two-layer PDF pipeline -> 6 Lance tables (deep golden)")
    ap.add_argument("--manifest", required=True, help="PDF manifest jsonl（sample_id/source_id + file_path）")
    ap.add_argument("--task", default=None,
                    help="任务 JSON（仓库相对或绝对）；给出则按其 pipeline 声明从注册表绑定算子，不给按默认声明")
    ap.add_argument("--out-dir", required=True, help="6 张 Lance 表输出目录")
    ap.add_argument("--document-batch-size", type=int, default=None,
                    help="Explicit candidate: bound derived output accumulation by document batches")
    ap.add_argument("--bind-content", action="store_true",
                    help="Explicit candidate: bind source IDs to raw PDF sha256 before timed processing")
    ap.add_argument("--result-json", default=None, help="写 golden run_result JSON（供 check_golden_acceptance）")
    ap.add_argument("--metrics-json", default=None, help="写 metrics JSON")
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="分块字符数；默认取声明的 text_chunk_mapper.chunk_size（256），显式给出须与声明一致")
    ap.add_argument("--ocr-dpi", type=int, default=150)
    ap.add_argument("--ocr-lang", default="eng")
    ap.add_argument("--no-ocr", action="store_true", help="禁用 OCR 兜底（仅文本层，扫描件将全部 none）")
    ap.add_argument("--use-ray", action="store_true", help="用 Daft + Ray 并行；固定资源的 Ray 档位下自动开启")
    ap.add_argument("--ray-num-cpus", type=int, default=None, help="Ray 核数；固定资源的 Ray 档位下被档位覆盖")
    ap.add_argument("--object-partitions", type=int, default=None, help="文档层分区数，默认取 Ray 档位的值")
    ap.add_argument("--udf-concurrency", type=int, default=None, help="UDF 进程实例数，默认取 Ray 档位的值")
    ap.add_argument("--udf-mode", choices=["actor_pool", "process"], default="actor_pool",
                    help="actor_pool：常驻进程 actor 池（分区排入固定 actor）；process：无状态按分区子进程，Ray 按空闲 CPU 动态派发")
    ap.add_argument("--document-order", choices=["input", "largest_first"], default="input",
                    help="文档派发顺序（仅 --use-ray）：input=原序；largest_first=按页数均衡装入分区、最重分区先派发（只改调度，输出按原序还原）")
    args = ap.parse_args()

    from paths import resolve_data_path
    from runner.ray_profile import active_budget, effective_ray_cpus, ray_init_args, udf_concurrency_for
    from runner.two_layer_pdf import run_two_layer_pdf

    use_ray = args.use_ray or active_budget()["ray_cpus"] is not None
    object_partitions = args.object_partitions or active_budget()["ray_cpus"]  # 实际取 min(文档数, 核数)
    udf_concurrency = args.udf_concurrency or udf_concurrency_for(1)
    if use_ray:  # 必须在任何 daft 执行前启动本地 Ray；档位决定核数、内存和绑核
        import daft
        import ray
        if not ray.is_initialized():
            ray.init(address="local", ignore_reinit_error=True, include_dashboard=False,
                     **ray_init_args(effective_ray_cpus(args.ray_num_cpus)))
        daft.set_runner_ray()
        from runner.ray_profile import record_primary_runtime
        record_primary_runtime("pdf")

    # manifest 路径：登记表在**仓库**(configs/)，历史输入 manifest 在**数据根**——
    # 两处都试，仓库根优先，首个存在的胜（避免把 configs/ 误拼到数据根找不到）。
    def _resolve_manifest(arg: str) -> Path:
        p = Path(arg)
        if p.is_absolute():
            return p
        cands = [Path.cwd() / p, _REPO_ROOT / p]
        try:
            cands.append(Path(resolve_data_path(arg)))
        except Exception:
            pass
        for c in cands:
            if c.exists():
                return c
        return _REPO_ROOT / p  # 兜底：报错信息用仓库相对

    rows = _read_manifest(_resolve_manifest(args.manifest))
    # manifest 里 file_path 相对时按数据根解析（样本在数据根，非仓库）
    for r in rows:
        fp = str(r.get("file_path") or "")
        if fp and not Path(fp).is_absolute():
            r["file_path"] = str(resolve_data_path(fp))

    task = None
    if args.task:
        task_path = Path(args.task) if Path(args.task).is_absolute() else _REPO_ROOT / args.task
        task = json.loads(task_path.read_text(encoding="utf-8"))
    metrics = run_two_layer_pdf(
        rows, args.out_dir, chunk_size=args.chunk_size,
        pipeline=(task or {}).get("pipeline"), task_id=(task or {}).get("task_id"),
        ocr_dpi=args.ocr_dpi, ocr_lang=args.ocr_lang, enable_ocr=not args.no_ocr,
        use_ray=use_ray, object_partitions=object_partitions, udf_concurrency=udf_concurrency, udf_mode=args.udf_mode, document_order=args.document_order,
        document_batch_size=args.document_batch_size, bind_content=args.bind_content)

    from runner.op_ledger import write_operator_receipt
    write_operator_receipt(metrics["operator_execution"], "pdf")
    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        # golden CLI 消费 {pipeline_id: run_result}
        Path(args.result_json).write_text(
            json.dumps({task_path.stem if args.task else "pipeline_pdf_full_min_v1": metrics["run_result"]}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    if args.metrics_json:
        Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[two-layer-pdf] metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("run_result",)},
                     ensure_ascii=False, indent=2))
    print(f"[two-layer-pdf] {metrics['n_documents']} docs → {metrics['n_pages']} pages / "
          f"{metrics['n_blocks']} blocks / {metrics.get('n_tables', 0)} tables / "
          f"{metrics['n_chunks']} chunks / {metrics['n_failures']} failures")
    print(f"[two-layer-pdf] document_status: {metrics['document_status_breakdown']} "
          f"failures: {metrics['failure_breakdown']}")
    for t, uri in metrics["lance_outputs"].items():
        print(f"[two-layer-pdf]   {t} -> {uri}")
    if not metrics["n_chunks"] and metrics["failure_breakdown"].get("embedding_failed", 0):
        print("PDF embedding produced zero chunks. Check the embedding model and pdf_failures output.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
