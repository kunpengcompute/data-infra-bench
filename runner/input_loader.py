"""
任务输入解析模块：将 task JSON 的 input 段解析为 runner 可用的统一结构。

在本基准架构中的角色：
- 支持 synthetic_text（内存合成）与 lance（列式存储 + 可选 JSONL 镜像）两种输入 kind；
- 解析 manifest.json 获取 rows、field、jsonl_path、samples 等元数据；
- 输出 resolved_input 供 daft_ray（Lance/synthetic）与 datajuicer_native（JSONL）共用；
- 统一 dataset_uri、rows、field 字段，使各 engine runner 接口一致。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paths import resolve_data_path

_URL_SCHEMES = ("http://", "https://", "file://", "s3://", "gs://", "oss://")


def _resolve_manifest_path(value: Any) -> str:
    """manifest 内文件路径:相对 → 数据根(跨机可移植);绝对/URL 原样返回(现有绝对 manifest 零影响)。"""
    s = str(value or "")
    if not s or s.startswith(_URL_SCHEMES):
        return s
    import os as _os
    if _os.path.isabs(s):
        return s
    try:
        return str(resolve_data_path(s))
    except Exception:
        return s


def safe_int(v: Any, default: int = 0) -> int:
    """安全地将任意值转为 int，失败时返回 default。"""
    try:
        return int(v)
    except Exception:
        return default


def build_synthetic_text_input(inp: dict[str, Any]) -> dict[str, Any]:
    """
    构建 synthetic_text 类型的 resolved_input。

    从 samples 循环填充 rows 行文本，供 Daft from_pydict 直接使用。
    """
    rows = safe_int(inp.get("rows", 0))
    field = inp.get("field", "text")
    samples = inp.get("samples") or []
    if rows <= 0 or not samples:
        raise ValueError("synthetic_text input requires positive rows and non-empty samples")
    data = [samples[i % len(samples)] for i in range(rows)]
    return {
        "kind": "synthetic_text",
        "field": field,
        "rows": rows,
        "data": data,
        "dataset_uri": "synthetic://in-memory",
        "samples": samples,
    }


def _resolve_target_rows(target_rows: Any, inp: dict[str, Any], unique: int) -> int:
    """放大目标行数:profile target_rows > input.target_rows > repeat×unique > input.rows。

    用于把小 manifest(N=20)循环放大到几千行,让算子窗口压过 ~7s 框架启动,进入 compute-bound。

    ``input.rows`` 是早期 task 已有的声明行数。manifest 输入曾只把它当 samples
    fallback 的行数，导致把 2 改成更大的数也仍只跑原始两行。现在仅在它大于
    manifest 实际行数时用作扩容目标；绝不拿它截断真实 manifest。
    """
    t = safe_int(target_rows)
    if t > 0:
        return t
    t = safe_int(inp.get("target_rows", 0))
    if t > 0:
        return t
    r = safe_int(inp.get("repeat", 0))
    if r > 1 and unique > 0:
        return unique * r
    # 兼容 task 中已有的 rows 声明。max 保证旧的 rows=2 不会截断后来扩大的
    # 真实 manifest，也让将 rows 调大确实带来可观测的输入放大。
    return max(unique, safe_int(inp.get("rows", 0)))


def build_file_manifest_input(inp: dict[str, Any], target_rows: Any = None) -> dict[str, Any]:
    """
    构建 file_manifest 类型的 resolved_input。

    用于音频/视频算子 benchmark：输入为文件路径列表。
    - 若指定 manifest_path，从 JSONL 读取
    - 否则从 samples 循环填充（samples 为文件路径模板或实际路径）
    - N 放大：target_rows/repeat 时把 manifest 行循环到目标行数（daft 用 data、DJ 用放大后 jsonl，
      两引擎一致）；唯一行数/放大倍数写入 unique_rows/repeat_factor，避免把重复行误读为真实唯一样本。
    """
    import json as _json
    import math
    import tempfile

    rows = safe_int(inp.get("rows", 0))
    field = inp.get("field", "file_path")
    manifest_path = inp.get("manifest_path")
    samples = inp.get("samples") or []

    if manifest_path:
        mp = resolve_data_path(manifest_path)
        if mp.is_file():
            objs: list[dict] = []
            with open(mp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        objs.append(_json.loads(line))
            unique = len(objs)
            # 输入内容指纹从**唯一行 + 原始(相对)路径**算：不把机器相关的绝对路径写进跨机一致性口径
            # （N 放大不改逻辑数据集身份；相对 manifest 跨机指纹稳定，利 P5-A input parity）。
            from runner.input_fingerprint import content_fingerprint_generic
            manifest_fingerprint = content_fingerprint_generic(objs)
            # 目标字段路径解析：相对本地路径 → $VOLC_DE_BENCH_ROOT；绝对路径 + 带 scheme 的 URI 不动。
            # daft 的 data 与 DJ 的 jsonl 必须用**同一份已解析路径**（否则两引擎读到不同源）。
            resolved_objs = [{**o, field: _resolve_manifest_path(o.get(field, ""))} for o in objs]
            target = _resolve_target_rows(target_rows, inp, unique)
            repeat_factor = 1.0
            exec_objs = resolved_objs
            if target > unique > 0:
                factor = math.ceil(target / unique)
                exec_objs = (resolved_objs * factor)[:target]
                repeat_factor = round(target / unique, 3)
            # 总是写一份**已解析**的 jsonl 供 DJ native（含多模态字段）；**不复用原始 manifest**
            # （原始是相对/别机绝对路径，DJ 直接读会找不到文件 → 静默 0 行成功）。
            _suffix = f".x{target}" if target > unique else ".resolved"
            resolved_jsonl = Path(tempfile.gettempdir()) / f"{mp.stem}{_suffix}.jsonl"
            with open(resolved_jsonl, "w", encoding="utf-8") as g:
                for o in exec_objs:
                    g.write(_json.dumps(o, ensure_ascii=False) + "\n")
            jsonl_out = str(resolved_jsonl)
            paths = [o.get(field, "") for o in exec_objs]  # 已解析
            # 显式 input.id_field：把清单里的样本键（如 sample_id）一并带进数据，写出时与产物同行，
            # 下游可按它关联回原图。缺键直接报错，不补造。未声明时行为不变（只有路径一列）。
            id_field = inp.get("id_field")
            id_data = None
            if id_field:
                missing = sum(1 for o in exec_objs if o.get(id_field) in (None, ""))
                if missing:
                    raise ValueError(f"file_manifest id_field {id_field!r} missing in {missing} rows of {mp}")
                id_data = [str(o[id_field]) for o in exec_objs]
            return {
                "kind": "file_manifest",
                "field": field,
                "rows": len(paths),
                "data": paths,
                "id_field": id_field or None,
                "id_data": id_data,
                "dataset_uri": f"file://{mp}",
                # 已解析 jsonl（daft data 同源），供 DJ native 读取
                "jsonl_path": jsonl_out,
                "samples": samples,
                "unique_rows": unique,
                "repeat_factor": repeat_factor,
                "target_rows": target if target > unique else None,
                "input_fingerprint": manifest_fingerprint,
            }

    if rows <= 0 and not samples:
        raise ValueError("file_manifest input requires positive rows or non-empty samples")

    # 从 samples 循环生成
    data = [samples[i % len(samples)] for i in range(rows)] if rows > 0 else list(samples)
    return {
        "kind": "file_manifest",
        "field": field,
        "rows": len(data),
        "data": data,
        "dataset_uri": "file://generated",
        "samples": samples,
        "unique_rows": len(set(data)) if data else 0,
        "repeat_factor": 1.0,
        "target_rows": None,
    }


def _load_manifest_for_lance(lance_path: Path, inp: dict[str, Any]) -> dict[str, Any] | None:
    """
    加载 Lance 数据集关联的 manifest.json。

    查找顺序：input.manifest_path → lance_path.manifest.json → 同目录 sibling manifest。
    """
    manifest_path = inp.get("manifest_path")
    if manifest_path:
        mp = resolve_data_path(manifest_path)
        if mp.is_file():
            with open(mp, encoding="utf-8") as f:
                return json.load(f)
    guess = lance_path.with_suffix(".manifest.json")
    if guess.is_file():
        with open(guess, encoding="utf-8") as f:
            return json.load(f)
    sibling = lance_path.parent / (lance_path.name.replace(".lance", "") + ".manifest.json")
    if sibling.is_file():
        with open(sibling, encoding="utf-8") as f:
            return json.load(f)
    return None


def _load_canonical_media_sidecar(lance_path: Path, inp: dict[str, Any]) -> dict[str, Any] | None:
    """加载 canonical media Lance 的 mirror sidecar。

    查找顺序：input.mirror_meta → sibling `<base>.mirror.meta.json`。
    """
    meta_rel = inp.get("mirror_meta") or inp.get("sidecar_path")
    if meta_rel:
        mp = resolve_data_path(meta_rel)
        if mp.is_file():
            with open(mp, encoding="utf-8") as f:
                return json.load(f)
    # canonical media dataset 命名: fixtures/canonical/<source>_<kind>.lance
    sibling = lance_path.parent / (lance_path.name.replace(".lance", "") + ".mirror.meta.json")
    if sibling.is_file():
        with open(sibling, encoding="utf-8") as f:
            return json.load(f)
    return None


def _canonical_media_jsonl_path(lance_path: Path, inp: dict[str, Any]) -> Path | None:
    """解析 canonical media 的 JSONL mirror 路径。"""
    jsonl_rel = inp.get("jsonl_mirror") or inp.get("jsonl_path")
    if jsonl_rel:
        return resolve_data_path(jsonl_rel)
    sibling = lance_path.parent / (lance_path.name.replace(".lance", "") + ".mirror.jsonl")
    return sibling if sibling.is_file() else None


def resolve_task_input(task: dict[str, Any], cluster_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    解析 task["input"] 为 runner 统一的 resolved_input 字典。

    根据 kind 分派到 synthetic_text / file_manifest / lance / parquet 路径；
    lance 类型会附带 jsonl_path（供 datajuicer_native 使用）与 manifest 元数据。
    cluster_profile.bench_target_rows / target_rows：file_manifest 的 N 放大目标（优先于 input 字段）。
    """
    inp = task["input"]
    kind = inp.get("kind", "synthetic_text")
    cp = cluster_profile or {}
    bench_target = cp.get("bench_target_rows") or cp.get("target_rows")

    if kind == "synthetic_text":
        out = build_synthetic_text_input(inp)
        out["jsonl_path"] = None
        out["lance_path"] = None
        return out

    if kind == "file_manifest":
        out = build_file_manifest_input(inp, target_rows=bench_target)
        out.setdefault("jsonl_path", None)  # manifest 模式下已由 builder 填入，samples 模式为 None
        out["lance_path"] = None
        return out

    if kind == "lance":
        lance_rel = inp.get("path") or inp.get("lance_path")
        if not lance_rel:
            raise ValueError("lance input requires path or lance_path")
        lance_path = resolve_data_path(lance_rel)
        if not lance_path.exists():
            raise FileNotFoundError(
                f"Lance dataset not found: {lance_path}. "
                f"Run scripts/data/primary7_datasets.py for the public workload first."
            )
        manifest = _load_manifest_for_lance(lance_path, inp)
        field = inp.get("field") or (manifest or {}).get("field", "text")
        modality = inp.get("modality") or (manifest or {}).get("modality")
        rows = safe_int(inp.get("rows") or (manifest or {}).get("rows", 0))
        # input_rows 真实化：用 Lance 数据集实际行数覆盖 task/manifest 声明值，
        # 消除「声明 32/1000 但真实处理 2 万」的统计点标签假象（两引擎共用此 rows）。
        try:
            import lance

            actual_rows = lance.dataset(str(lance_path)).count_rows()
            if actual_rows > 0:
                rows = actual_rows
        except Exception:
            pass
        # JSONL 镜像路径：task 显式指定或 manifest 中记录，供 DJ native 引擎读取
        jsonl_rel = inp.get("jsonl_mirror") or (manifest or {}).get("jsonl_path")
        jsonl_path = resolve_data_path(jsonl_rel) if jsonl_rel else _canonical_media_jsonl_path(lance_path, inp)
        if jsonl_path and not jsonl_path.is_file() and manifest and manifest.get("jsonl_path"):
            jsonl_path = Path(manifest["jsonl_path"])

        # sidecar 不再限 media：text Lance 也读同名 .mirror.meta.json 取 dataset_fingerprint
        # （由 build_input_fingerprint_sidecar 一次性生成），供 golden input_fingerprint。
        sidecar = _load_canonical_media_sidecar(lance_path, inp)
        input_fingerprint = None
        checksum_rollup = None
        if sidecar:
            input_fingerprint = sidecar.get("dataset_fingerprint")
            checksum_rollup = sidecar.get("checksum_rollup")
        path_keys = [field]
        if modality in ("image", "audio", "video") and field == "file_path":
            path_keys.append(f"{modality}_path")

        out = {
            "kind": "lance",
            "field": field,
            "rows": rows,
            "lance_path": lance_path,
            "jsonl_path": jsonl_path,
            "dataset_uri": str(lance_path),
            "manifest": manifest,
            "modality": modality,
            "mirror_meta": sidecar,
            "input_fingerprint": input_fingerprint,
            "checksum_rollup": checksum_rollup,
            "path_keys": path_keys,
            "samples": inp.get("samples") or (manifest or {}).get("samples") or [],
            # 冻结在数据里的源文档 ID（如 text_neardup_s0 的 source_doc_id）：需要“按源输入顺序
            # 保留首条”的算子用它，而不是运行期按分区生成的 ID。
            "id_field": inp.get("id_field") or (manifest or {}).get("id_field"),
        }
        return out

    if kind == "parquet":
        parquet_rel = inp.get("path") or inp.get("parquet_path")
        if not parquet_rel:
            raise ValueError("parquet input requires path or parquet_path")
        parquet_path = resolve_data_path(parquet_rel)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet input not found: {parquet_path}")
        import pyarrow.parquet as pq

        files = [parquet_path] if parquet_path.is_file() else sorted(parquet_path.rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"Parquet input has no .parquet files: {parquet_path}")
        rows = sum(pq.ParquetFile(str(f)).metadata.num_rows for f in files)
        return {
            "kind": "parquet",
            "field": inp.get("field", "text"),
            "rows": rows,
            "parquet_path": parquet_path,
            "lance_path": None,
            "jsonl_path": None,
            "dataset_uri": str(parquet_path),
            "manifest": None,
            "modality": inp.get("modality", "text"),
            "samples": [],
        }

    raise NotImplementedError(f"Unsupported input kind: {kind}")
