"""Fixed input adaptation for the seven active pipelines' target datasets.

The contract lives in configs/pipelines/primary7_datasets.json. This module turns the published
upstream layout under $VOLC_DE_BENCH_ROOT/raw into the fixed inputs the task versions read:

  text   FineWeb-Edu parquet shards        -> Lance (text, source_doc_id, fineweb_id)
  image  WebVision 2.0 train tar parts     -> canonical image Lance
  audio  Common Voice 22.0 per-subset tars -> canonical audio Lance
  video  Open-Sora-Plan pixabay tar.gz     -> canonical video Lance
  pdf    pdfa-eng-wds WebDataset shards    -> PDF manifest JSONL

Rules that must not drift between machines or reruns:
  * archives and members are enumerated in sorted order; extraction is idempotent per archive;
  * only members with an included extension are kept, excluded extensions are counted, never silent;
  * sample IDs come from upstream names, not from enumeration order, so adding shards never
    renumbers existing samples; duplicate IDs fail the build unless the contract defines a dedupe rule;
  * every output gets a build record with archive list, member counts, bytes and checksum rollup.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/pipelines/primary7_datasets.json"
BUILD_RECORD_VERSION = 1
FILE_DATASETS = ("image", "audio", "video", "pdf")
TEXT_LANCE_SOURCE = "lance_source"     # raw_dir/<this>/<name>.lance: a text corpus already built from the shards
SHARED_DEST = ("image", "video")      # all archives extract into one directory; markers list each archive's members


def load_contract(path: Path = CONFIG) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != 1:
        raise ValueError("unsupported primary7 dataset contract version")
    return value


def spec_for(name: str, contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    datasets = (contract or load_contract())["datasets"]
    if name not in datasets:
        raise KeyError(f"unknown dataset {name!r}; expected one of {sorted(datasets)}")
    spec = dict(datasets[name])
    if spec.get("unchanged"):
        raise ValueError(f"{name}: dataset is prepared by its own entry ({spec['unchanged']})")
    return spec


def data_root() -> Path:
    from paths import de_bench_root
    return de_bench_root().resolve()


def expand_url_files(patterns: Iterable[str]) -> list[str]:
    """Expand `name_{00..32}.tar` style ranges, keeping zero padding."""
    out: list[str] = []
    for pattern in patterns:
        m = re.search(r"\{(\d+)\.\.(\d+)\}", pattern)
        if not m:
            out.append(pattern)
            continue
        lo, hi, width = int(m.group(1)), int(m.group(2)), len(m.group(1))
        out += [pattern[:m.start()] + str(i).zfill(width) + pattern[m.end():] for i in range(lo, hi + 1)]
    return out


MARKER_RE = re.compile(r"^\.(?P<archive>.+)\.extracted\.json$")


def marker_glob(spec: Mapping[str, Any]) -> str:
    """Where extraction markers sit under extract_dir (see archive_dest)."""
    return {"audio": "*/*/.*.extracted.json", "pdf": "*/.*.extracted.json"}.get(spec["kind"], ".*.extracted.json")


def marker_archive_rel(spec: Mapping[str, Any], marker_rel: str) -> str | None:
    """The raw_dir-relative archive path an extraction marker stands for (marker path relative to extract_dir)."""
    path = PurePosixPath(marker_rel)
    m = MARKER_RE.match(path.name)
    if not m:
        return None
    name = m.group("archive")
    if spec["kind"] == "audio":            # extracted/<locale>/<subset>/.<name>.extracted.json
        return f"audio/{path.parent.parent.name}/{path.parent.name}/{name}" if len(path.parts) == 3 else None
    prefix = PurePosixPath(spec["archive_glob"]).parent
    return name if str(prefix) == "." else f"{prefix}/{name}"


def list_archives(spec: Mapping[str, Any], root: Path, only: Iterable[str] | None = None) -> list[Path]:
    """Archives under raw_dir matching archive_glob; `only` narrows to names / globs relative to raw_dir.

    An archive already extracted elsewhere and copied here without its tar (extract_dir holds its members and
    extraction marker, e.g. a colleague's processed data on the storage host) is listed at its raw_dir path
    although that file is absent; extract_archive then reuses the marker, and the build record is the same as
    from the tar (the checksum rollup is over the member files)."""
    import fnmatch
    raw = root / spec["raw_dir"]
    found = sorted(p for p in raw.glob(spec["archive_glob"]) if p.is_file())
    if spec.get("extract_dir"):
        base = root / spec["extract_dir"]
        have = {p.relative_to(raw).as_posix() for p in found}
        for marker in base.glob(marker_glob(spec)):
            rel = marker_archive_rel(spec, marker.relative_to(base).as_posix())
            if rel and rel not in have and fnmatch.fnmatch(rel, spec["archive_glob"]):
                found.append(raw / rel)
                have.add(rel)
        found.sort()
    if only is None:
        return found
    pats = list(only)
    return [p for p in found if any(fnmatch.fnmatch(p.relative_to(raw).as_posix(), pat) for pat in pats)]


def scale_selection(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The contract's rough formal-scale selection (an estimate until a load run freezes it in scale_freeze.json)."""
    sel = spec.get("scale_estimate")
    if not sel:
        raise ValueError(f"{spec.get('case_id')}: no scale_estimate in the contract")
    return sel


def _ext(name: str) -> str:
    return PurePosixPath(name).suffix.lower()


def archive_dest(spec: Mapping[str, Any], root: Path, archive: Path) -> Path:
    """Where an archive's members land. Layout is fixed per dataset, never derived from content."""
    base = root / spec["extract_dir"]
    if spec["kind"] == "audio":            # raw/.../audio/<locale>/<subset>/<locale>_<subset>_<n>.tar
        return base / archive.parent.parent.name / archive.parent.name
    if spec["kind"] == "pdf":              # one directory per WebDataset shard
        return base / archive.name.split(".")[0]
    return base                            # image / video: member paths are already unique


def _safe_member_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe archive member path: {name}")
    return path


def extract_archive(spec: Mapping[str, Any], root: Path, archive: Path) -> dict[str, Any]:
    """Extract the kept members of one archive. Re-running reuses the recorded result."""
    dest = archive_dest(spec, root, archive)
    marker = dest / f".{archive.name}.extracted.json"
    if not archive.is_file():             # extracted members and marker copied without the tar
        if not marker.is_file():
            raise FileNotFoundError(f"{archive}: neither the archive nor its extraction marker {marker}")
        done = json.loads(marker.read_text(encoding="utf-8"))
        if spec["kind"] in SHARED_DEST and "kept_members" not in done:
            raise ValueError(f"{marker}: no kept_members, cannot use the extraction without its archive")
        return dict(done, from_marker=True)
    size = archive.stat().st_size
    if marker.is_file():
        done = json.loads(marker.read_text(encoding="utf-8"))
        if done.get("archive_bytes") == size and (spec["kind"] not in SHARED_DEST or "kept_members" in done):
            return done
    include, exclude = set(spec["include_ext"]), set(spec.get("exclude_ext") or [])
    stats: dict[str, Any] = {"archive": archive.name, "archive_bytes": size, "members": 0, "kept": 0,
                             "excluded_by_ext": {}, "other_ext": {}}
    if spec["kind"] in SHARED_DEST:
        stats["kept_members"] = []
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            stats["members"] += 1
            ext = _ext(member.name)
            if ext in include:
                target = dest / _safe_member_path(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                tmp = target.with_name(target.name + ".part")
                with open(tmp, "wb") as f:
                    while chunk := src.read(1 << 20):
                        f.write(chunk)
                os.replace(tmp, target)
                stats["kept"] += 1
                if spec["kind"] in SHARED_DEST:
                    stats["kept_members"].append(_safe_member_path(member.name).as_posix())
            else:
                key = "excluded_by_ext" if ext in exclude else "other_ext"
                stats[key][ext or "<none>"] = stats[key].get(ext or "<none>", 0) + 1
    marker.write_text(json.dumps(stats, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def sample_key(spec: Mapping[str, Any], root: Path, path: Path) -> tuple[str, str]:
    """(sample_id, split) for an extracted file, following the contract's id_rule and split_rule."""
    rel = path.relative_to(root / spec["extract_dir"]).as_posix()
    stem_rel = rel[: -len(path.suffix)] if path.suffix else rel
    kind, prefix = spec["kind"], spec["source_dataset"]
    if kind == "audio":
        locale, subset = rel.split("/")[:2]
        return f"{prefix}:{path.stem}", f"{locale}/{subset}"
    if kind == "pdf":
        shard = rel.split("/")[0]
        return f"{shard}/{path.stem}", "train"
    return f"{prefix}:{stem_rel}", "train"


def discover(spec: Mapping[str, Any], root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Kept files -> ordered entries with stable IDs; applies the contract's dedupe rule."""
    base = root / spec["extract_dir"]
    include = set(spec["include_ext"])
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in include
                   and not p.name.endswith(".part"))
    entries: dict[str, dict[str, Any]] = {}
    duplicates = 0
    priority = {s: i for i, s in enumerate(spec.get("subset_priority") or [])}
    for path in files:
        sid, split = sample_key(spec, root, path)
        entry = {"sample_id": sid, "split": split, "path": path}
        if sid in entries:
            if not spec.get("dedupe"):
                raise ValueError(f"duplicate sample_id {sid}: {entries[sid]['path']} and {path}")
            duplicates += 1
            old = entries[sid]["split"].split("/")[-1]
            if priority.get(split.split("/")[-1], len(priority)) < priority.get(old, len(priority)):
                entries[sid] = entry
            continue
        entries[sid] = entry
    ordered = sorted(entries.values(), key=lambda e: e["sample_id"])
    return ordered, {"files_found": len(files), "duplicates_dropped": duplicates}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def hash_entries(entries: list[dict[str, Any]], workers: int) -> None:
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for entry, digest in zip(entries, pool.map(lambda e: _sha256(e["path"]), entries)):
            entry["sha256"] = digest
            entry["bytes"] = entry["path"].stat().st_size


def canonical_rows(spec: Mapping[str, Any], root: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows matching configs/input_contracts/canonical_lance_media.schema.json (fingerprint stamped later)."""
    return [{"sample_id": e["sample_id"], "source_dataset": spec["source_dataset"], "modality": spec["kind"],
             "file_path": str(e["path"]), "rel_path": e["path"].relative_to(root).as_posix(),
             "sha256": e["sha256"], "bytes": int(e["bytes"]), "split": e["split"]} for e in entries]


def pdf_manifest_rows(root: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep PDF manifest rows: run_two_layer_pdf resolves the data-root-relative file_path."""
    return [{"sample_id": e["sample_id"], "source_id": e["sample_id"],
             "file_path": e["path"].relative_to(root).as_posix(), "bytes": int(e["bytes"]),
             "sha256": e["sha256"], "shard": e["sample_id"].split("/")[0]} for e in entries]


def checksum_rollup(entries: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for digest in sorted(e["sha256"] for e in entries):
        h.update(digest.encode())
    return h.hexdigest()


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"record_version": BUILD_RECORD_VERSION, **record}, ensure_ascii=False,
                               indent=1, sort_keys=True) + "\n", encoding="utf-8")


def build_files(name: str, *, root: Path | None = None, limit: int = 0, per_split_limit: int = 0,
                only: Iterable[str] | None = None, workers: int = 8,
                contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Extract archives, then write the fixed output for image / audio / video / pdf.

    only: archive names / globs relative to raw_dir (default: every archive present);
    limit: first N samples by sample_id; per_split_limit: first N samples by sample_id within each split.
    """
    spec = spec_for(name, contract)
    if spec["kind"] not in FILE_DATASETS:
        raise ValueError(f"{name} is not an archive dataset")
    root = (root or data_root()).resolve()
    archives = list_archives(spec, root, only)
    if not archives:
        raise FileNotFoundError(f"no archives match {spec['raw_dir']}/{spec['archive_glob']} (only={only})")
    extracted = [extract_archive(spec, root, a) for a in archives]
    entries, found = discover(spec, root)
    if only is not None:      # members extracted from archives outside the selection stay out of this build
        if spec["kind"] in SHARED_DEST:
            dest = archive_dest(spec, root, archives[0])
            names = {m for s in extracted for m in s["kept_members"]}
            entries = [e for e in entries if e["path"].relative_to(dest).as_posix() in names]
        else:
            dests = {archive_dest(spec, root, a) for a in archives}
            entries = [e for e in entries if any(d in e["path"].parents for d in dests)]
    if per_split_limit > 0:
        counts: dict[str, int] = {}
        kept = []
        for e in entries:
            if counts.get(e["split"], 0) < per_split_limit:
                kept.append(e)
                counts[e["split"]] = counts.get(e["split"], 0) + 1
        entries = kept
    if limit > 0:
        entries = entries[:limit]
    if not entries:
        raise ValueError(f"{name}: no members with {spec['include_ext']} after extraction")
    hash_entries(entries, workers)
    excluded: dict[str, int] = {}
    other: dict[str, int] = {}
    for s in extracted:
        for k, v in s["excluded_by_ext"].items():
            excluded[k] = excluded.get(k, 0) + v
        for k, v in s["other_ext"].items():
            other[k] = other.get(k, 0) + v
    out = spec["output"]
    record = {"dataset": spec["dataset"], "case_id": spec["case_id"], "contract": "configs/pipelines/primary7_datasets.json",
              "archives": [{"name": s["archive"], "bytes": s["archive_bytes"], "members": s["members"], "kept": s["kept"]}
                           for s in extracted],
              "members_total": sum(s["members"] for s in extracted), "kept_total": sum(s["kept"] for s in extracted),
              "archives_from_markers": sum(1 for s in extracted if s.get("from_marker")) or None,
              "excluded_by_ext": excluded, "other_ext": other, **found, "limit": limit or None,
              "per_split_limit": per_split_limit or None, "only": list(only) if only is not None else None,
              "rows": len(entries), "bytes_total": sum(e["bytes"] for e in entries),
              "checksum_rollup": checksum_rollup(entries)}
    if spec["kind"] == "pdf":
        manifest = root / out["manifest"]
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest, "w", encoding="utf-8") as f:
            for row in pdf_manifest_rows(root, entries):
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        record["output"] = out["manifest"]
    else:
        from runner import canonical_contract as cc
        from scripts.data.build_media_lance import (build_mirror_rows, stamp_input_fingerprint,
                                                    write_canonical_lance, write_jsonl_mirror)
        rows = canonical_rows(spec, root, entries)
        fingerprint = stamp_input_fingerprint(rows)
        lance_path = root / out["lance"]
        base = lance_path.with_suffix("")
        write_canonical_lance(lance_path, rows)
        write_jsonl_mirror(Path(f"{base}.mirror.jsonl"), build_mirror_rows(rows, spec["kind"]))
        meta = cc.build_mirror_metadata(source_lance_path=lance_path, dataset_fingerprint=fingerprint,
                                        row_count=len(rows), rollup=cc.checksum_rollup(rows))
        Path(f"{base}.mirror.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        record.update(output=out["lance"], input_fingerprint=fingerprint)
    write_record(root / out["record"], record)
    return record


def build_text(*, root: Path | None = None, limit_rows: int = 0, batch_rows: int = 65536,
               only: Iterable[str] | None = None, contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """FineWeb-Edu parquet shards -> Lance (text, source_doc_id ordinal, fineweb_id), its DJ JSONL mirror and the
    fingerprint sidecar, all streamed in one pass so the corpus is never held in memory."""
    import lance
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = spec_for("text", contract)
    root = (root or data_root()).resolve()
    raw = root / spec["raw_dir"]
    shards = sorted(p for p in raw.glob(spec["shard_glob"]) if p.is_file())
    if only is not None:
        import fnmatch
        pats = list(only)
        shards = [p for p in shards if any(fnmatch.fnmatch(p.relative_to(raw).as_posix(), pat) for pat in pats)]
    text_col, id_col = spec["columns"]["text"], spec["columns"]["upstream_id"]
    lance_sources = sorted(p for p in (raw / TEXT_LANCE_SOURCE).glob("*.lance") if p.is_dir())
    parquet_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in shards)
    use_lance = bool(lance_sources) and (not shards or bool(limit_rows and parquet_rows < limit_rows))
    if use_lance and len(lance_sources) > 1:
        raise ValueError(f"several Lance sources under {raw / TEXT_LANCE_SOURCE}: {[p.name for p in lance_sources]}")
    if not shards and not use_lance:
        raise FileNotFoundError(f"no parquet shards under {raw} (only={only})")
    schema = pa.schema([("text", pa.large_string()), ("source_doc_id", pa.int64()), ("fineweb_id", pa.large_string())])
    used: list[dict[str, Any]] = []
    prefix_check: dict[str, Any] | None = None

    def parquet_parts():
        for shard in shards:
            pf = pq.ParquetFile(shard)
            names = set(pf.schema_arrow.names)
            if {text_col, id_col} - names:
                raise ValueError(f"{shard}: missing columns {sorted({text_col, id_col} - names)}")
            yield ({"shard": shard.relative_to(raw).as_posix(), "bytes": shard.stat().st_size},
                   ((b.column(0), b.column(1)) for b in pf.iter_batches(batch_size=batch_rows, columns=[text_col, id_col])))

    def lance_parts():
        """A Lance corpus already built from the same shards (rows in shard path order, e.g. a colleague's
        processed text on the storage host): read in row order; the upstream id is kept when it has one."""
        source = lance.dataset(str(lance_sources[0]))
        names = set(source.schema.names)
        if text_col not in names:
            raise ValueError(f"{lance_sources[0]}: no {text_col!r} column ({sorted(names)})")
        ids = next((c for c in ("fineweb_id", id_col) if c in names), None)
        cols = [text_col] + ([ids] if ids else [])
        yield ({"lance": lance_sources[0].relative_to(raw).as_posix(), "rows": source.count_rows(), "id_column": ids},
               ((b.column(0), b.column(1) if ids else pa.nulls(b.num_rows, pa.large_string()))
                for b in source.to_batches(columns=cols, batch_size=batch_rows, scan_in_order=True)))

    if use_lance and shards:
        # The Lance rows must be the parquet rows in order: compare the first local shard's text with the
        # same leading Lance rows and record the result (a mismatch is reported, not fatal).
        first = pq.ParquetFile(shards[0])
        n = min(first.metadata.num_rows, limit_rows or first.metadata.num_rows)
        want, got, seen = hashlib.sha256(), hashlib.sha256(), 0
        for b in first.iter_batches(batch_size=batch_rows, columns=[text_col]):
            for t in b.column(0).slice(0, n - seen).to_pylist():
                want.update((t or "").encode("utf-8", errors="ignore") + b"\0")
            seen += min(b.num_rows, n - seen)
            if seen >= n:
                break
        seen = 0
        for b in lance.dataset(str(lance_sources[0])).to_batches(columns=[text_col], batch_size=batch_rows,
                                                                  scan_in_order=True):
            for t in b.column(0).slice(0, n - seen).to_pylist():
                got.update((t or "").encode("utf-8", errors="ignore") + b"\0")
            seen += min(b.num_rows, n - seen)
            if seen >= n:
                break
        prefix_check = {"parquet_shard": shards[0].relative_to(raw).as_posix(), "rows": n,
                        "rows_compared": seen, "match": seen == n and want.hexdigest() == got.hexdigest()}
    text_hash = hashlib.sha256()
    row_hashes: list[str] = []
    from runner.input_fingerprint import _row_hash
    out = spec["output"]
    mirror_path = root / out["jsonl_mirror"]
    mirror_path.parent.mkdir(parents=True, exist_ok=True)
    mirror = open(mirror_path, "w", encoding="utf-8")

    def batches():
        ordinal = 0
        for part, columns in (lance_parts() if use_lance else parquet_parts()):
            taken = 0
            for text_array, id_array in columns:
                if limit_rows and ordinal >= limit_rows:
                    break
                if limit_rows:
                    text_array = text_array.slice(0, limit_rows - ordinal)
                    id_array = id_array.slice(0, limit_rows - ordinal)
                n = len(text_array)
                texts = text_array.cast(pa.large_string())
                ids = id_array.cast(pa.large_string())
                for i, (t, uid) in enumerate(zip(texts.to_pylist(), ids.to_pylist())):
                    text_hash.update((t or "").encode("utf-8", errors="ignore") + b"\0")
                    row = {"text": t, "source_doc_id": ordinal + i, "fineweb_id": uid}
                    row_hashes.append(_row_hash(row))
                    mirror.write(json.dumps(row, ensure_ascii=False) + "\n")
                yield pa.record_batch([texts, pa.array(range(ordinal, ordinal + n), pa.int64()), ids], schema=schema)
                ordinal += n
                taken += n
            used.append({**part, "rows_taken": taken})
            if limit_rows and ordinal >= limit_rows:
                break

    lance_path = root / out["lance"]
    lance_path.parent.mkdir(parents=True, exist_ok=True)
    if lance_path.exists():
        import shutil
        shutil.rmtree(lance_path)
    try:
        lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), str(lance_path), mode="create")
    finally:
        mirror.close()
    rows = lance.dataset(str(lance_path)).count_rows()
    if rows != len(row_hashes):
        raise RuntimeError(f"Lance rows {rows} != mirror rows {len(row_hashes)}")
    roll = hashlib.sha256()
    for h in sorted(row_hashes):
        roll.update(h.encode("ascii"))
    fingerprint = roll.hexdigest()
    meta = {"source_lance_path": out["lance"], "source_lance_version": None, "dataset_fingerprint": fingerprint,
            "row_count": rows, "checksum_rollup": fingerprint, "fingerprint_algo": "content_fingerprint_generic",
            "jsonl_mirror": out["jsonl_mirror"]}
    (root / out["mirror_meta"]).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_id": lance_path.stem, "rows": rows, "field": "text", "id_field": "source_doc_id",
                "jsonl_path": out["jsonl_mirror"],
                "source": spec["source"]["repo"], "id_rule": spec["id_rule"],
                "builder": "scripts/data/primary7_datasets.py build text"}
    (root / out["manifest"]).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    record = {"dataset": spec["dataset"], "case_id": spec["case_id"], "contract": "configs/pipelines/primary7_datasets.json",
              "shards": used, "rows": rows, "limit": limit_rows or None, "only": list(only) if only is not None else None, "text_sha256": text_hash.hexdigest(),
              "source": "lance" if use_lance else "parquet", "lance_prefix_check": prefix_check,
              "input_fingerprint": fingerprint, "output": out["lance"], "jsonl_mirror": out["jsonl_mirror"]}
    write_record(root / out["record"], record)
    return record


def check(name: str, *, root: Path | None = None, contract: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compare the written output with its build record (row count and, for files, the checksum rollup)."""
    spec = spec_for(name, contract)
    root = (root or data_root()).resolve()
    record = json.loads((root / spec["output"]["record"]).read_text(encoding="utf-8"))
    problems: list[str] = []
    if name == "text" or spec.get("kind") in ("image", "audio", "video"):
        import lance
        ds = lance.dataset(str(root / spec["output"]["lance"]))
        if ds.count_rows() != record["rows"]:
            problems.append(f"rows {ds.count_rows()} != record {record['rows']}")
        if name == "text":
            with open(root / spec["output"]["jsonl_mirror"], encoding="utf-8") as f:
                mirror_rows = sum(1 for line in f if line.strip())
            if mirror_rows != record["rows"]:
                problems.append(f"DJ mirror rows {mirror_rows} != record {record['rows']}")
            meta = json.loads((root / spec["output"]["mirror_meta"]).read_text(encoding="utf-8"))
            if meta["dataset_fingerprint"] != record["input_fingerprint"]:
                problems.append("mirror sidecar fingerprint differs from build record")
        else:
            shas = ds.to_table(columns=["sha256"]).column("sha256").to_pylist()
            h = hashlib.sha256()
            for digest in sorted(shas):
                h.update(digest.encode())
            if h.hexdigest() != record["checksum_rollup"]:
                problems.append("checksum rollup differs from build record")
    else:
        lines = (root / spec["output"]["manifest"]).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if len(rows) != record["rows"]:
            problems.append(f"rows {len(rows)} != record {record['rows']}")
        if checksum_rollup(rows) != record["checksum_rollup"]:
            problems.append("checksum rollup differs from build record")
    return {"dataset": name, "ok": not problems, "problems": problems, "rows": record["rows"]}
