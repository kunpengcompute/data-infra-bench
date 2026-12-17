"""运行时代码的第三方 import 必须在 pyproject.toml 中声明（或登记为独立环境依赖）。

静态扫描 runner/ ops/ scripts/ 与根目录模块的全部 import（含函数内延迟 import），不依赖当前环境
装了什么：新增第三方 import 而未声明依赖时，此测试失败。
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN = ("runner", "ops", "scripts", "paths.py", "registry.py")

# import 名 → pyproject 中的发行包名
DECLARED = {
    "av": "av",
    "cv2": "opencv-python",
    "daft": "daft",
    "data_juicer": "py-data-juicer",
    "lance": "pylance",
    "numpy": "numpy",
    "pdf2image": "pdf2image",
    "pdfplumber": "pdfplumber",
    "psutil": "psutil",
    "pyarrow": "pyarrow",
    "pytesseract": "pytesseract",
    "ray": "ray",
    "rosbags": "rosbags",
    "selectolax": "selectolax",
    "samplerate": "samplerate",
    "sentence_transformers": "sentence-transformers",
    "yaml": "PyYAML",
}

# 不在 pyproject 中声明的 import：各自有独立环境或可选回退
EXTERNAL = {
    "nuscenes": "AD oracle 独立 venv（scripts/env/setup_nusc_oracle_venv.sh）",
    "pyquaternion": "AD oracle 独立 venv（scripts/env/setup_nusc_oracle_venv.sh）",
    "shapely": "AD oracle 独立 venv（scripts/env/setup_nusc_oracle_venv.sh）",
    "jsonschema": "可选：缺失时 parallelism_policy 明确报错并提示安装",
    "benchmarking": "Daft 源码树中的官方 TPC-H 模块（scripts/oob_tpch）",
    "pypdfium2": "pdfplumber 0.11.10 自带依赖（pypdfium2>=5.9.0）；只用于 PDF largest_first 派发估算页数，读不到时估 0、输出不变",
    "huggingface_hub": "一次性数据准备：scripts/data/fetch_cohere_v3_ids.py 在能访问 HF 的机器上取 Cohere v3 的 _id，benchmark 主机不运行",
}


def _local_modules() -> set[str]:
    names = {p.name for p in ROOT.iterdir() if p.is_dir()}
    names |= {p.stem for p in ROOT.rglob("*.py")}       # 含 scripts/ 内经 sys.path 引用的同级脚本
    return names


def _imports() -> dict[str, set[str]]:
    local = _local_modules()
    found: dict[str, set[str]] = {}
    for entry in SCAN:
        base = ROOT / entry
        files = base.rglob("*.py") if base.is_dir() else [base]
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module.split(".")[0]]
                else:
                    continue
                for name in names:
                    if name in sys.stdlib_module_names or name in local or name == "__future__":
                        continue
                    found.setdefault(name, set()).add(str(f.relative_to(ROOT)))
    return found


def _declared_dists() -> set[str]:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return {m.lower() for m in re.findall(r'"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*(?:==|>=|<=|~=|<|>)', text)}


def test_every_third_party_import_is_declared_or_registered():
    unknown = {m: sorted(f)[:3] for m, f in _imports().items() if m not in DECLARED and m not in EXTERNAL}
    assert not unknown, f"未登记的第三方 import（在 pyproject.toml 声明后加入 DECLARED，或登记到 EXTERNAL）：{unknown}"


def test_declared_imports_resolve_to_pyproject_dependencies():
    dists = _declared_dists()
    used = _imports()
    missing = {m: DECLARED[m] for m in used if m in DECLARED and DECLARED[m].lower() not in dists}
    assert not missing, f"代码 import 了但 pyproject.toml 未声明：{missing}"
