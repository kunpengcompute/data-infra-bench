"""
路径解析：统一 de_bench 目录布局。

服务器标准布局::
    $VOLC_DE_BENCH_ROOT/
        venv/
        fixtures/          # Lance + JSONL + manifest
        outputs/perf/      # benchmark 结果 JSON
        <repo>/           # 本基准包
        lance-main/        # 源码（安装时）
        Daft-main/
        data-juicer-main/

本地开发：若未设置 VOLC_DE_BENCH_ROOT 且无 Daft-main 同级目录，则回退到仓库 `.de_bench/`。
"""
from __future__ import annotations

import os
from pathlib import Path

# 仓库根目录（本文件所在目录）
SIM_ROOT = Path(__file__).resolve().parent


def de_bench_root() -> Path:
    """
    解析 benchmark 根目录。

    优先级：
    1. 环境变量 VOLC_DE_BENCH_ROOT（服务器部署必设）
    2. 仓库内与 Daft-main / data-juicer-main 同级的目录（源码树安装）
    3. 仓库下 .de_bench/（本地轻量开发）
    """
    env = os.environ.get("VOLC_DE_BENCH_ROOT", "").strip()
    if env:
        return Path(env).resolve()

    root = SIM_ROOT.parent
    if root.name == "benchmarks":
        root = root.parent

    # 典型服务器：de_bench 与三方源码并列
    if (root / "Daft-main").is_dir() or (root / "data-juicer-main").is_dir():
        return root.resolve()

    local = root / ".de_bench"
    local.mkdir(parents=True, exist_ok=True)
    return local.resolve()


def dj_source_root() -> Path | None:
    """定位 data-juicer 源码树（vendored），找不到返回 None（调用方退回 pip 包）。

    data-juicer-main 和 models 一样，**不一定在 $VOLC_DE_BENCH_ROOT 下**，也可能在同级的
    `$VOLC_DE_BENCH_ROOT/../de_bench`。
    候选顺序与 dj_native._candidate_model_cache_dirs 保持一致：

    1. 环境变量 VOLC_DJ_SOURCE_ROOT（显式指定，最高优先）
    2. $VOLC_DE_BENCH_ROOT/data-juicer-main
    3. $VOLC_DE_BENCH_ROOT/../de_bench/data-juicer-main（数据根与源码树并列的布局）
    """
    env = os.environ.get("VOLC_DJ_SOURCE_ROOT", "").strip()
    if env:
        p = Path(env).expanduser()
        return p.resolve() if p.is_dir() else None

    root = de_bench_root()
    for cand in (root / "data-juicer-main", root.parent / "de_bench" / "data-juicer-main"):
        if cand.is_dir():
            return cand.resolve()
    return None


def fixtures_dir() -> Path:
    """固定数据集目录：$DE_BENCH/fixtures/"""
    d = de_bench_root() / "fixtures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def outputs_dir() -> Path:
    """benchmark 输出根目录：$DE_BENCH/outputs/"""
    d = de_bench_root() / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# 检出目录名不写死：仓库可以被检出成任意目录名。
# 同时接受以仓库名为前缀的路径。
_REPO_DIR_ALIASES = (SIM_ROOT.name, "data-infra-bench")


def resolve_sim_path(path: str | Path) -> Path:
    """
    解析相对仓库根的路径（task JSON、脚本参数等）。

    支持：
    - 绝对路径且文件存在
    - 相对 SIM_ROOT 的路径（如 tasks/foo.json）
    - 含仓库目录名前缀的长路径（取该前缀之后的部分）；
      前缀按实际检出目录名识别，并兼容历史名称
    """
    p = Path(path)
    if p.is_absolute() and p.is_file():
        return p
    if p.is_file():
        return p.resolve()
    parts = p.parts
    for alias in _REPO_DIR_ALIASES:
        if alias in parts:
            p = Path(*parts[parts.index(alias) + 1 :])
            break
    candidate = SIM_ROOT / p
    if candidate.is_file():
        return candidate.resolve()
    if p.is_absolute():
        return p
    return candidate.resolve()


def resolve_data_path(path: str | Path) -> Path:
    """
    解析相对 de_bench 根的数据路径（fixtures、manifest 等）。

    例：fixtures/text_web_clean_200k.lance → $DE_BENCH/fixtures/...
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return (de_bench_root() / p).resolve()


def portable_data_path(path: str | Path) -> str:
    """把绝对路径转成**相对数据根**的可移植字符串（供 manifest/产物写入，跨机通用）。

    与 resolve_data_path 互逆：数据根下的文件 → 相对路径（如 raw/extracted/images/x.jpg），
    读取端由 resolve_data_path 按各机 $VOLC_DE_BENCH_ROOT 还原。**不在数据根下的路径保持绝对**
    （无法相对化）；带 scheme 的 URI（http/s3…）原样返回。杜绝把机器绝对前缀烘进 manifest。
    """
    s = str(path)
    if "://" in s:                       # URI 不动
        return s
    p = Path(s)
    if not p.is_absolute():              # 已是相对 → 原样（可移植）
        return s
    try:
        return str(p.resolve().relative_to(de_bench_root().resolve()))
    except (ValueError, OSError):        # 不在数据根下 → 只能保持绝对
        return s
