#!/usr/bin/env python3
"""环境漂移门禁：核对某个 conda env 的实际装包版本 vs `deploy/benchmark_env_pins.yml`。

为什么需要它
------------
ARM 的 `xdj` 长期缺 `PyYAML` 和 `py-data-juicer`（pin 文件明确要求后者 1.5.2），但因为
DJ 在 sweep 里一直没跑到 `import data_juicer` 那一步（前面还堵着 python 路径、JSONL mirror、
write_lance sink 三层错误），这个漂移几天都没暴露。等它暴露时，`_ensure_data_juicer_importable`
又"贴心地"回退到源码树 —— 于是 ARM 跑 vendored DJ、x86 跑 pip DJ，两机实现不同，而
`document_minhash_deduplicator` 是 divergent 算子，跨架构对比直接失效且**无人察觉**。

结论：环境是否符合 pin，必须在跑 benchmark **之前**独立校验，不能等运行期 import 失败来发现。

用法
----
    # 校验当前 python 所在 env（按路径里的 /envs/<name>/ 猜 env 名）
    python scripts/env/check_env_pins.py

    # 显式指定
    python scripts/env/check_env_pins.py --env xdj --python /root/miniconda3/envs/xdj/bin/python

    # 两机两环境全查（跑前门禁）
    for e in xarch xdj; do
      python scripts/env/check_env_pins.py --env $e --python "$(conda info --base)/envs/$e/bin/python" || exit 1
    done

退出码：0=符合；1=有缺失/版本不符；2=用法或 pin 文件问题。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_PINS = _REPO / "deploy" / "benchmark_env_pins.yml"

# pin 文件里的发行包名 -> 该包在 importlib.metadata 里的候选名。
# 多数同名；py-data-juicer 是发行名，import 名是 data_juicer（见 runner/env_metadata._LIB_DISTS）。
_DIST_ALIASES: dict[str, tuple[str, ...]] = {
    "py-data-juicer": ("py-data-juicer", "data-juicer", "data_juicer"),
    "daft": ("daft", "getdaft"),
    "pylance": ("pylance", "lance"),
    "av": ("av", "PyAV"),
}

# 发行名 -> import 名。dist 元数据查不到时用它真实 import 读 __version__。
# 为什么需要：conda 装的包不一定有 pip dist-info，只查元数据会把它们误报成"缺失"
# （例如 DJ 明明能跑，pyarrow 却报缺失）。误报会导致乱装包、反而搞坏环境。
_IMPORT_NAMES: dict[str, str] = {
    "py-data-juicer": "data_juicer",
    "pylance": "lance",
    "lance-namespace": "lance_namespace",
    "opencv-python": "cv2",
    "sentence-transformers": "sentence_transformers",
}

# 在目标 python 里执行：先查 dist 元数据（轻、无副作用）；查不到才 import 兜底。
_PROBE = r"""
import importlib, json, sys
from importlib.metadata import version, PackageNotFoundError
spec = json.loads(sys.argv[1])
out = {}
for logical, info in spec.items():
    v, how = None, "missing"
    for c in info["dists"]:
        try:
            v = version(c); how = "dist"; break
        except PackageNotFoundError:
            continue
        except Exception:
            continue
    if v is None:
        mod = info["module"]
        try:
            m = importlib.import_module(mod)
            v = getattr(m, "__version__", None)
            how = "import" if v else "import_no_version"
            if not v:
                v = "?"
        except Exception:
            pass
    out[logical] = {"version": v, "how": how}
print(json.dumps({"packages": out, "python": ".".join(map(str, sys.version_info[:3]))}))
"""


def _guess_env_name(python_path: str) -> str | None:
    m = re.search(r"/envs/([^/]+)/", python_path)
    return m.group(1) if m else None


def _load_pins(path: Path) -> dict:
    import yaml
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    envs = (doc or {}).get("envs") or {}
    if not envs:
        raise SystemExit(f"[check_env_pins] {path} 里没有 envs 段")
    return envs


def probe(python: str, pinned: dict[str, str]) -> dict:
    spec = {
        name: {
            "dists": list(_DIST_ALIASES.get(name, (name,))),
            "module": _IMPORT_NAMES.get(name, name.replace("-", "_")),
        }
        for name in pinned
    }
    r = subprocess.run([python, "-c", _PROBE, json.dumps(spec)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise SystemExit(f"[check_env_pins] 探测失败（{python}）：\n{r.stderr.strip()}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description="核对 conda env 实际版本 vs benchmark_env_pins.yml")
    ap.add_argument("--python", default=sys.executable, help="目标 env 的 python（默认当前解释器）")
    ap.add_argument("--env", default=None, help="pin 文件里的 env 名（默认从 python 路径猜）")
    ap.add_argument("--pins", default=str(_DEFAULT_PINS))
    ap.add_argument("--strict-python", action="store_true", help="python 版本不符也判失败（默认仅告警）")
    args = ap.parse_args()

    env_name = args.env or _guess_env_name(args.python)
    if not env_name:
        print(f"[check_env_pins] 猜不出 env 名（python={args.python}），请用 --env 指定", file=sys.stderr)
        return 2

    envs = _load_pins(Path(args.pins))
    if env_name not in envs:
        print(f"[check_env_pins] pin 文件里没有 env '{env_name}'，已知：{sorted(envs)}", file=sys.stderr)
        return 2

    spec = envs[env_name]
    pinned: dict[str, str] = spec.get("packages") or {}

    got = probe(args.python, pinned)
    actual: dict[str, dict] = got["packages"]

    # how: dist=pip 元数据 / import=元数据缺失但能 import(多半 conda 装) / missing=真的没有
    _HOW = {"dist": "", "import": " (import)", "import_no_version": " (import,无版本号)"}
    rows: list[tuple[str, str, str, str]] = []
    bad = 0
    for name, want in sorted(pinned.items()):
        info = actual.get(name) or {"version": None, "how": "missing"}
        have, how = info["version"], info["how"]
        if have is None:
            verdict, bad = "❌ 缺失", bad + 1
        elif have == "?":
            verdict = "⚠️ 已装但读不到版本"
        elif have != want:
            verdict, bad = "❌ 不符", bad + 1
        else:
            verdict = "✅"
        rows.append((name, want, (have or "-") + _HOW.get(how, ""), verdict))

    print(f"env={env_name}  python={args.python}")
    print(f"python 版本: pin={spec.get('python')}  实际={got['python']}"
          + ("" if got["python"] == spec.get("python") else "   ⚠️ 不符"))
    if args.strict_python and got["python"] != spec.get("python"):
        bad += 1
    print(f"{'package':24s} {'pinned':14s} {'actual':24s} verdict")
    print("-" * 72)
    for name, want, have, verdict in rows:
        print(f"{name:24s} {want:14s} {have:24s} {verdict}")

    if bad:
        print(f"\n[check_env_pins] {env_name}: {bad} 项不符 pin 文件 → 该环境的 benchmark 结果不可跨机合表。")
        print("[check_env_pins] 修法见 deploy/benchmark_env_pins.yml 的 build 字段 / docs/ops/INSTALL_DEPLOY.md。")
        return 1
    print(f"\n[check_env_pins] {env_name}: 全部符合 pin ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
