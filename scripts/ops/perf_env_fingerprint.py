#!/usr/bin/env python3
"""性能锁指纹（相5 地基）：采集 + 校验「除 CPU 架构外」的全部非 CPU 变量。

跨架构 benchmark 只允许一个变量 = CPU 架构(ARM↔x86)。其余必须两机一致，否则数字作废：
- 软件栈版本(daft/ray/lance/pyarrow/numpy/BLAS 后端/ffmpeg/tesseract/python)
- 线程锁(OMP/OPENBLAS/MKL/NUMEXPR/RAYON/TOKENIZERS)
- 逻辑核数、CPU 频率 governor、内存量级、NUMA 节点数

用法：
    # 采集本机指纹 → JSON
    python3 scripts/ops/perf_env_fingerprint.py --out env_$(uname -m).json
    # 两机指纹对比（断言除架构外一致；不一致 exit 1）
    python3 scripts/ops/perf_env_fingerprint.py --check env_aarch64.json env_x86_64.json

被 scripts/ops/perf_lock_preflight.sh 调用（先 export 线程锁再采指纹）。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys

# 这些键两机**预期不同**（CPU 架构这一个变量本身），对比时忽略。
_ARCH_KEYS = {"arch", "cpu_model", "hostname", "timestamp_utc", "cpu_flags"}
# 硬性：两机不一致则跨架构对比**直接作废**（软件栈/算子库/线程锁/频率策略）。
_HARD_MATCH = {
    "python_version", "blas", "governor",
    "pkg_daft", "pkg_ray", "pkg_lance", "pkg_data_juicer",
    "pkg_pyarrow", "pkg_numpy", "pkg_cv2",
    "pkg_av", "pkg_av_has_open", "pkg_av_codec_close",
    "pkg_librosa", "pkg_soxr", "libsamplerate",  # DJ 媒体依赖(漏锁踩坑:av12 / libsamplerate)
    "ffmpeg", "tesseract",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM",
}
# 软性/上下文：总核数/NUMA/总内存两机本就不同，但我们把并行锁到 4 线程/4 CPU，
# 再用 numactl 绑单 NUMA 节点即可消除其影响 → 报告但不作废。
_SOFT_MATCH = {"logical_cores", "numa_nodes", "mem_total_gb_tier"}


def _cmd(args: list[str]) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return (out.stdout or out.stderr or "").strip()
    except Exception as ex:
        return f"MISSING({type(ex).__name__})"


def _pkg(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "importable"))
    except Exception:
        return "MISSING"


def _blas() -> str:
    """numpy BLAS 后端（openblas/mkl/...）+ 简版指纹。架构敏感算子(BGE/embedding)走它。"""
    try:
        import numpy as np
        cfg = getattr(np, "__config__", None)
        if cfg and hasattr(cfg, "show"):
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    cfg.show(mode="dicts")  # numpy>=1.26
                except TypeError:
                    cfg.show()
            txt = buf.getvalue().lower()
            for name in ("openblas", "mkl", "blis", "accelerate", "atlas"):
                if name in txt:
                    return name
        return "unknown"
    except Exception:
        return "MISSING"


def _has_libsamplerate() -> str:
    """DJ 音频重采样依赖系统 libsamplerate；缺则 audio 链 OSError 崩。"""
    try:
        import ctypes.util
        if ctypes.util.find_library("samplerate"):
            return "ok"
    except Exception:
        pass
    try:
        import samplerate  # noqa: F401
        return "ok"
    except Exception:
        return "MISSING"


def _av_api_status() -> tuple[str, str]:
    """PyAV API 完整性：x86 曾残缺到没有 av.open，ARM 曾缺 codec close。"""
    try:
        import av
        has_open = "yes" if hasattr(av, "open") else "NO"
    except Exception:
        return "MISSING", "MISSING"
    try:
        from av.video.codeccontext import VideoCodecContext as C
        has_close = "yes" if hasattr(C, "close") else "NO"
    except Exception:
        has_close = "MISSING"
    return has_open, has_close


def _governor() -> str:
    p = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        with open(p) as f:
            return f.read().strip()
    except Exception:
        return "unknown"


def _numa_nodes() -> int:
    try:
        import glob
        n = len(glob.glob("/sys/devices/system/node/node[0-9]*"))
        return n or 1
    except Exception:
        return 1


def _mem_total_gb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except Exception:
        pass
    return 0.0


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("model name", "cpu model")) or "part" in line.lower()[:12]:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _mem_tier(gb: float) -> str:
    """内存量级（精确值两机难全等，按量级分档断言一致即可）。"""
    for t in (8, 16, 32, 64, 128, 256, 512, 1024):
        if gb <= t * 1.15:
            return f"~{t}GB"
    return ">1TB"


def collect() -> dict:
    import time
    mem = _mem_total_gb()
    env = os.environ
    av_has_open, av_codec_close = _av_api_status()
    ffmpeg = _cmd(["ffmpeg", "-version"])
    tesseract = _cmd(["tesseract", "--version"])
    fp = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "arch": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count() or 0,
        "python_version": platform.python_version(),
        "governor": _governor(),
        "numa_nodes": _numa_nodes(),
        "mem_total_gb": mem,
        "mem_total_gb_tier": _mem_tier(mem),
        "blas": _blas(),
        "pkg_daft": _pkg("daft"),
        "pkg_ray": _pkg("ray"),
        "pkg_lance": _pkg("lance"),
        "pkg_data_juicer": _pkg("data_juicer"),
        "pkg_pyarrow": _pkg("pyarrow"),
        "pkg_numpy": _pkg("numpy"),
        "pkg_cv2": _pkg("cv2"),
        "pkg_av": _pkg("av"),          # PyAV：DJ video 算子；v12 移除 VideoCodecContext.close 致 out=0
        "pkg_av_has_open": av_has_open,
        "pkg_av_codec_close": av_codec_close,
        "pkg_librosa": _pkg("librosa"),
        "pkg_soxr": _pkg("soxr"),
        "pkg_torch": _pkg("torch"),  # optional：仅用于 Daft-only vectorize/torchcodec 扩展链
        "libsamplerate": _has_libsamplerate(),  # DJ 音频重采样系统库；缺则 audio 链崩
        "ffmpeg": ffmpeg.splitlines()[0] if ffmpeg else "MISSING",
        "tesseract": tesseract.splitlines()[0] if tesseract else "MISSING",
    }
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
        fp[v] = env.get(v, "<unset>")
    return fp


def diff(a: dict, b: dict) -> dict[str, list[tuple[str, object, object]]]:
    """返回 {'hard': [...], 'soft': [...]}：不一致的键 (key, a_val, b_val)。架构键忽略。"""
    out: dict[str, list] = {"hard": [], "soft": []}
    for tier, keys in (("hard", _HARD_MATCH), ("soft", _SOFT_MATCH)):
        for k in sorted(keys):
            av, bv = a.get(k), b.get(k)
            if av != bv:
                out[tier].append((k, av, bv))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="性能锁环境指纹采集/校验")
    ap.add_argument("--out", help="采集并写指纹 JSON 到此路径")
    ap.add_argument("--check", nargs=2, metavar=("FP_A", "FP_B"), help="对比两机指纹,不一致 exit 1")
    args = ap.parse_args()

    if args.check:
        a = json.load(open(args.check[0], encoding="utf-8"))
        b = json.load(open(args.check[1], encoding="utf-8"))
        d = diff(a, b)
        print(f"== 性能锁对比: {a.get('arch')} vs {b.get('arch')} ==")
        print(f"  (架构本身不同是预期: {a.get('cpu_model')} | {b.get('cpu_model')})")
        if d["soft"]:
            print(f"  ⚠ {len(d['soft'])} 项软性/上下文不同(锁 4 线程 + numactl 绑单节点可消除,不作废):")
            for k, av, bv in d["soft"]:
                print(f"     - {k}: {av!r}  ≠  {bv!r}")
        if not d["hard"]:
            print("  ✅ 硬性要素(软件栈/线程锁/频率)全一致 —— 跨架构对比成立。")
            sys.exit(0)
        print(f"  ❌ {len(d['hard'])} 项硬性不一致(对比作废,必须先对齐):")
        for k, av, bv in d["hard"]:
            print(f"     - {k}: {av!r}  ≠  {bv!r}")
        sys.exit(1)

    fp = collect()
    print(json.dumps(fp, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(fp, f, ensure_ascii=False, indent=2)
        print(f"\n[wrote] {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
