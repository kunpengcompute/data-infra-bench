"""D4 scale freeze 纯逻辑 + 度量核心（设计裁定 2026-07-03 D4 框架第一阶段）。

职责：把一份 scale 输入**度量**成 freeze sidecar（files/bytes/sha256 rollup/rows/
partition/source/version），并做**阈值评估**与**跨机 parity 比对**。全部为可单测的纯逻辑
+ 文件系统度量（不需 daft；Lance 行数/分片探测按需 lazy import lance）。

设计 硬规则（本模块保证）：
- 不用 raw 目录大小当唯一 scale 证据：度量给结构化字段（files/bytes/sha256 rollup/rows/
  partition），非一个笼统的 du。
- 阈值 TBD（null/"TBD"）→ 只让框架 dry-run 通过，**不解封正式 perf**（perf_unblocked=False）。
- 不把 smoke/canonical 小样本自动升级成 scale：升级与否由 scale_config 显式声明，度量只如实报数。

sidecar schema（freeze_scale_input.py 落盘，check_scale_parity.py 比对）::
    pipeline / modality / input_path
    files / bytes / sha256_rollup            # 结构化 scale 证据
    rows / partition_spec                    # Lance 探测（可 None）
    metrics{duration_s,frames,segments,pages,...}  # 模态特有，如能采（否则 None）
    source_dataset / source_version          # 来自 scale_config
    threshold_status / unmet_thresholds / perf_unblocked
    generated_at / git_commit                # 溯源（**不进 parity 比对**）
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Mapping

# 跨机 parity 必须一致的字段（generated_at/git_commit 天然随机/随时变，排除在外）。
PARITY_KEYS = (
    "files", "bytes", "sha256_rollup", "rows", "partition_spec",
    "source_dataset", "source_version",
)
# 模态特有度量若两侧都非 None 才比（如能采）。
PARITY_METRIC_KEYS = ("duration_s", "frames", "segments", "pages", "objects")

_TBD = (None, "TBD", "tbd")


def _sha256_file(path: Path, _bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_path(path: str | Path) -> dict[str, Any]:
    """度量输入路径 → {files, bytes, sha256_rollup}。

    rollup = sha256(排序后的 "相对路径\\0文件哈希\\n" 拼接)——同一份数据（逐字节相同）在两台
    机器上 rollup 必然一致；改任一文件字节/新增/删除都会翻 rollup。单文件与目录都支持。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"scale 输入不存在: {p}")
    if p.is_file():
        files = [(p.name, p)]
    else:
        files = sorted(
            ((str(f.relative_to(p)), f) for f in p.rglob("*") if f.is_file()),
            key=lambda t: t[0],
        )
    total_bytes = 0
    roll = hashlib.sha256()
    for rel, f in files:
        total_bytes += f.stat().st_size
        roll.update(rel.encode("utf-8"))
        roll.update(b"\0")
        roll.update(_sha256_file(f).encode("ascii"))
        roll.update(b"\n")
    return {"files": len(files), "bytes": total_bytes, "sha256_rollup": roll.hexdigest()}


def lance_probe(path: str | Path) -> dict[str, Any] | None:
    """探测 Lance 数据集行数 / 分片规格；非 Lance 或 lance 不可用返回 None（不 silent 造数）。"""
    try:
        import lance
    except Exception:
        return None
    try:
        ds = lance.dataset(str(path))
        frags = ds.get_fragments()
        return {"rows": int(ds.count_rows()),
                "partition_spec": {"num_fragments": len(frags)}}
    except Exception:
        return None


def _modality_thresholds(scale_config: Mapping[str, Any], modality: str) -> dict[str, Any]:
    mods = scale_config.get("modalities") or {}
    return dict(mods.get(modality) or {})


def evaluate_thresholds(
    sidecar: Mapping[str, Any],
    scale_config: Mapping[str, Any],
) -> dict[str, Any]:
    """按模态阈值评估 sidecar：任一阈值 TBD → status=TBD 且 perf 不解封；
    全部有值 → 逐项比较（未达标进 unmet）。

    阈值键约定 `<度量>_min`（rows_min/bytes_min/files_min/objects_min/duration_s_min/
    frames_min/segments_min/pages_min/…），度量值取 sidecar 顶层或 metrics 内同名字段。
    """
    modality = sidecar.get("modality")
    thresholds = _modality_thresholds(scale_config, modality)
    metrics = dict(sidecar.get("metrics") or {})

    def _observed(metric_name: str) -> Any:
        if metric_name in sidecar and sidecar[metric_name] is not None:
            return sidecar[metric_name]
        return metrics.get(metric_name)

    has_tbd = False
    unmet: list[str] = []
    checked = 0
    for key, want in thresholds.items():
        if not key.endswith("_min"):
            continue
        if want in _TBD:
            has_tbd = True
            continue
        checked += 1
        metric_name = key[: -len("_min")]
        got = _observed(metric_name)
        if got is None:
            unmet.append(f"{metric_name} 未采集（阈值 {want}）")
        elif got < want:
            unmet.append(f"{metric_name}={got} < {want}")

    if has_tbd or checked == 0:
        status = "TBD"
    elif unmet:
        status = "below"
    else:
        status = "met"
    # perf 解封需：无 TBD、达标、且 config 全局允许（默认 False，阈值未拍板不解封）
    unblocked = (status == "met") and bool(scale_config.get("unblock_perf", False))
    return {"threshold_status": status, "unmet_thresholds": unmet, "perf_unblocked": unblocked}


def build_sidecar(
    pipeline: str,
    modality: str,
    input_path: str | Path,
    scale_config: Mapping[str, Any],
    *,
    extra_metrics: Mapping[str, Any] | None = None,
    measure_fn: Callable[[str | Path], dict[str, Any]] | None = None,
    lance_probe_fn: Callable[[str | Path], dict[str, Any] | None] | None = None,
    now_fn: Callable[[], str] | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """组装 freeze sidecar。measure_fn/lance_probe_fn/now_fn 调用时注入（便于单测），
    默认走真实度量。source_dataset/version/partition_spec 覆盖来自 scale_config.pipelines。"""
    measure = measure_fn or measure_path
    probe = lance_probe_fn if lance_probe_fn is not None else lance_probe
    now = now_fn or (lambda: __import__("datetime").datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))

    pipe_cfg = dict((scale_config.get("pipelines") or {}).get(pipeline) or {})

    sidecar: dict[str, Any] = {
        "pipeline": pipeline,
        "modality": modality,
        "input_path": str(input_path),
        "rows": None,
        "partition_spec": pipe_cfg.get("partition_spec"),
        "metrics": dict(extra_metrics or {}),
        "source_dataset": pipe_cfg.get("source_dataset"),
        "source_version": pipe_cfg.get("source_version"),
        "generated_at": now(),
        "git_commit": git_commit,
    }
    sidecar.update(measure(input_path))  # files / bytes / sha256_rollup

    probed = probe(input_path)
    if probed:
        sidecar["rows"] = probed.get("rows")
        if probed.get("partition_spec") is not None and sidecar["partition_spec"] is None:
            sidecar["partition_spec"] = probed["partition_spec"]

    sidecar.update(evaluate_thresholds(sidecar, scale_config))
    return sidecar


def compare_sidecars(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """跨机 parity 比对两份 sidecar，返回差异列表（空=一致）。溯源字段不比。"""
    diffs: list[str] = []
    for k in PARITY_KEYS:
        va, vb = a.get(k), b.get(k)
        if va != vb:
            diffs.append(f"{k}: A={va!r} != B={vb!r}")
    ma, mb = a.get("metrics") or {}, b.get("metrics") or {}
    for k in PARITY_METRIC_KEYS:
        va, vb = ma.get(k), mb.get(k)
        if va is not None and vb is not None and va != vb:
            diffs.append(f"metrics.{k}: A={va!r} != B={vb!r}")
    # pipeline/modality 也必须同源
    for k in ("pipeline", "modality"):
        if a.get(k) != b.get(k):
            diffs.append(f"{k}: A={a.get(k)!r} != B={b.get(k)!r}")
    return diffs
