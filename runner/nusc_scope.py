"""nuScenes input scope and process metrics shared by the video build and ingest stages."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any


def _resolve_nusc_root(nusc_root: str | None) -> str:
    if nusc_root:
        return nusc_root
    env = os.environ.get("VOLC_NUSC_ROOT", "").strip()
    if env:
        return env
    de = os.environ.get("VOLC_DE_BENCH_ROOT", "").strip()
    if de:
        return str(Path(de) / "raw" / "extracted" / "nuscenes")
    return ""


def scene_names_sha256(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest()

def load_tier(scope_config: str | Path, version: str, tier: str) -> dict[str, Any]:
    """从已提交的分档清单取 (version, tier) → {names, names_sha256, 两个 rollup}；清单自身 sha 不符即拒绝。"""
    cfg = json.loads(Path(scope_config).read_text(encoding="utf-8"))
    tiers = (cfg.get("datasets", {}).get(version) or {}).get("tiers") or {}
    if tier not in tiers:
        raise ValueError(f"{scope_config} 没有 {version} 的分档 {tier!r}（已有：{sorted(tiers)}）；"
                         f"正式范围只能取已提交清单")
    t = tiers[tier]
    names = list(t["scene_names"])
    if len(set(names)) != len(names) or scene_names_sha256(names) != t["names_sha256"]:
        raise ValueError(f"{scope_config} 分档 {version}/{tier} 的 scene 清单与 names_sha256 不符（被改动？）")
    return {"tier": tier, "names": names, "names_sha256": t["names_sha256"],
            "sensor_rollup_sha256": t.get("sensor_rollup_sha256"),
            "camera_sweeps_rollup_sha256": t.get("camera_sweeps_rollup_sha256")}

def resolve_scene_tokens(tables_dir: Path, names: list[str]) -> list[str]:
    """scene.name → token（保持清单顺序）；清单里任一名字不在表里即失败，不静默缩小范围。"""
    import lance
    rows = lance.dataset(str(tables_dir / "scene.lance")).to_table(columns=["token", "name"]).to_pylist()
    by_name = {r["name"]: r["token"] for r in rows}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"分档里 {len(missing)} 个 scene 不在 {tables_dir}/scene.lance：{missing[:10]}")
    return [by_name[n] for n in names]

class _Meter:
    def __init__(self, interval_s: float = 0.2):
        try:
            import psutil
            self._ps = psutil
            self._proc = psutil.Process()
        except Exception:  # noqa: BLE001 — 没 psutil 就不计，结果里记 None，不编数
            self._ps = None
        self._peak = 0.0
        self._stop = threading.Event()
        self._interval = interval_s
        self._thread: threading.Thread | None = None

    def _tree(self):
        procs = [self._proc]
        try:
            procs += self._proc.children(recursive=True)
        except self._ps.Error:
            pass
        return procs

    def _rss_mb(self) -> float:
        tot = 0
        for p in self._tree():
            try:
                tot += p.memory_info().rss
            except self._ps.Error:
                pass
        return tot / 2 ** 20

    def cpu_s(self) -> float | None:
        if self._ps is None:
            return None
        tot = 0.0
        for p in self._tree():
            try:
                t = p.cpu_times()
                tot += t.user + t.system
            except self._ps.Error:
                pass
        return tot

    def start(self) -> None:
        if self._ps is None:
            return

        def loop():
            while not self._stop.wait(self._interval):
                self._peak = max(self._peak, self._rss_mb())
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def reset_peak(self) -> None:
        if self._ps is not None:
            self._peak = self._rss_mb()

    def peak_mb(self) -> float | None:
        return None if self._ps is None else round(max(self._peak, self._rss_mb()), 1)

    def stop(self) -> None:
        self._stop.set()
