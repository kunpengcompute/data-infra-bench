"""
Daft 侧与 Data-Juicer 1.5.2 对齐的文本清洗、切块与精确去重实现。

仅供显式候选 runner.text_alignment_candidate 使用，不接入旧 registry 或默认任务。直接调用 DJ 算子对象：
每个进程按（算子名，参数）构造一次并缓存，之后逐行调用该对象的方法。DJ 的 `process` 包装层带
skip_op_error 容错，这里调的是未包装的 `process_batched` / `compute_hash`，出错直接抛出。

- 清洗类 mapper：str → str。
- text_chunk_mapper：一行展开为多行，返回 [{"chunk_index", "text"}]，由独立候选展开；
  保留 DJ 返回的空字符串块；仅空列表展开后的 null 行会去掉。
- document_deduplicator：返回 DJ 的去重哈希（默认对 strip() 后的文本取 md5），保留首次出现的行由
  独立候选按输入顺序完成。

DJ 算子的基类用 **kwargs 接收参数，未知键会被静默忽略（旧任务的 text_chunk_mapper chunk_size 就是这样
失效的），因此构造前先按 DJ 1.5.2 各算子 __init__ 的显式参数做白名单校验。
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Callable

from ops.datajuicer_official_text_ops import _ensure_data_juicer_importable

# DJ 1.5.2 各算子 __init__ 的显式参数（tests 在装了 DJ 的环境核对与 DJ 签名一致）。
# text_chunk_mapper 的 tokenizer / trust_remote_code 会在 worker 里加载 HF 模型，基准不使用，故不放行。
DJ_ALIGNED_MAPPER_PARAMS: dict[str, frozenset[str]] = {
    "clean_html_mapper": frozenset(),
    "clean_links_mapper": frozenset({"pattern", "repl"}),
    "clean_email_mapper": frozenset({"pattern", "repl"}),
    "clean_copyright_mapper": frozenset(),
    "fix_unicode_mapper": frozenset({"normalization"}),
    "punctuation_normalization_mapper": frozenset(),
    "whitespace_normalization_mapper": frozenset(),
    "text_chunk_mapper": frozenset({"max_len", "split_pattern", "overlap_len"}),
}
DJ_ALIGNED_DEDUP_PARAMS: dict[str, frozenset[str]] = {
    "document_deduplicator": frozenset({"lowercase", "ignore_non_character"}),
}
# 一行展开为多行的 mapper：结果是块列表，不能与 str → str 的 mapper 融合
ROW_EXPANDING_MAPPERS = frozenset({"text_chunk_mapper"})

# 输出依赖第三方库版本的算子。DJ 1.5.2 未声明这两个依赖，缺失时它的 LazyLoader 会在 worker 里
# 自动 pip 安装未锁版本的包，因此在构造 DJ 算子前先检查。锁定版本见 pyproject.toml 与 deploy/。
_DEP_PINS = {"clean_html_mapper": ("selectolax", "0.4.10"), "fix_unicode_mapper": ("ftfy", "6.3.1")}


def check_params(dj_ops: str, params: dict[str, Any] | None) -> dict[str, Any]:
    """参数必须是 DJ 该算子认识的键，否则报错（DJ 自己会静默忽略）。返回参数副本。"""
    allowed = DJ_ALIGNED_MAPPER_PARAMS.get(dj_ops)
    if allowed is None:
        allowed = DJ_ALIGNED_DEDUP_PARAMS[dj_ops]
    p = dict(params or {})
    unknown = sorted(set(p) - allowed)
    if unknown:
        raise ValueError(
            f"{dj_ops} 不接受参数 {unknown}（DJ 1.5.2 会静默忽略，结果与任务声明不符）；"
            f"可用参数：{sorted(allowed) or '无'}")
    return p


def text_dep_versions(dj_ops_list) -> dict[str, str]:
    """pipeline 用到的、输出依赖库版本的算子 → 实际库版本；缺库或版本不符时报错。"""
    import importlib.metadata as md

    ops = list(dict.fromkeys(dj_ops_list))
    out: dict[str, str] = {}
    for dj_ops in ops:
        if dj_ops not in _DEP_PINS:
            continue
        dist, pinned = _DEP_PINS[dj_ops]
        try:
            version = md.version(dist)
        except md.PackageNotFoundError:
            version = None
        if version != pinned:
            raise RuntimeError(
                f"{dj_ops} 需要 {dist}=={pinned}（DJ 1.5.2 未声明该依赖，缺失时会在运行中自动安装"
                f"未锁版本），当前环境：{version or '未安装'}。按 deploy/requirements-cross-arch.txt 安装。")
        out[dist] = version
    if "clean_html_mapper" in ops:
        import selectolax.parser  # noqa: F401  0.4.x 才有该模块（1.0 起移除）
    return out


def _params_key(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, ensure_ascii=False)


@lru_cache(maxsize=None)
def _dj_op(dj_ops: str, params_key: str) -> Any:
    """每个进程每组（算子，参数）只构造一次 DJ 算子对象。"""
    text_dep_versions([dj_ops])
    _ensure_data_juicer_importable()
    from data_juicer.ops.base_op import OPERATORS

    return OPERATORS.modules[dj_ops](**json.loads(params_key))


def make_dj_mapper(dj_ops: str, params: dict[str, Any] | None = None) -> Callable[[str], str]:
    """清洗类 mapper：逐行调用 DJ 算子的 process_batched（单元素批）。"""
    if dj_ops in ROW_EXPANDING_MAPPERS:
        raise ValueError(f"{dj_ops} 一行展开为多行，用 make_dj_chunker")
    key = _params_key(check_params(dj_ops, params))

    def fn(s: str) -> str:
        op = _dj_op(dj_ops, key)
        return op.process_batched({op.text_key: [s]})[op.text_key][0]

    fn.__qualname__ = fn.__name__ = f"dj_aligned_{dj_ops}"
    fn.volc_dj_ops = dj_ops
    return fn


def make_dj_chunker(params: dict[str, Any] | None = None) -> Callable[[str], list[dict[str, Any]]]:
    """text_chunk_mapper：返回该文档的块列表 [{"chunk_index": i, "text": 块}]，顺序同 DJ。"""
    key = _params_key(check_params("text_chunk_mapper", params))

    def fn(s: str) -> list[dict[str, Any]]:
        op = _dj_op("text_chunk_mapper", key)
        chunks = op.process_batched({op.text_key: [s]})[op.text_key]
        return [{"chunk_index": i, "text": c} for i, c in enumerate(chunks)]

    fn.__qualname__ = fn.__name__ = "dj_aligned_text_chunk_mapper"
    fn.volc_dj_ops = "text_chunk_mapper"
    return fn


def make_dj_doc_hash(params: dict[str, Any] | None = None) -> Callable[[str], str]:
    """document_deduplicator 的去重键：DJ compute_hash 的结果（默认 md5(text.strip())）。"""
    key = _params_key(check_params("document_deduplicator", params))

    def fn(s: str) -> str:
        op = _dj_op("document_deduplicator", key)
        from data_juicer.utils.constant import HashKeys

        return op.compute_hash({op.text_key: s})[HashKeys.hash]

    fn.__qualname__ = fn.__name__ = "dj_aligned_document_hash"
    return fn


# 默认参数下的清洗 mapper（ops.text_ops.MAPPER_REGISTRY 与 registry 用）；带参数时由 registry 另行构造
DJ_ALIGNED_MAPPERS: dict[str, Callable[[str], str]] = {
    op: make_dj_mapper(op) for op in DJ_ALIGNED_MAPPER_PARAMS if op not in ROW_EXPANDING_MAPPERS
}


# ---------------------------------------------------------------------------
# Daft 原生表达式路径的等价实现所需常量（DJ 1.5.2 源码的逐字拷贝；tests 在装了 DJ 的环境核对一致）
# ---------------------------------------------------------------------------
# data_juicer.ops.common.special_characters.VARIOUS_WHITESPACES（不含 \n \r \v \f，DJ 保留换行）
DJ_VARIOUS_WHITESPACES = frozenset(map(chr, (
    0x9, 0x20, 0x84, 0xA0, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008,
    0x2009, 0x200A, 0x200B, 0x200C, 0x200D, 0x202F, 0x205F, 0x2060, 0x3000, 0xFFFC)))
# Python str.strip() 无参时去掉的字符（str.isspace() 为真的全部码点）
PY_STRIP_WHITESPACES = frozenset(map(chr, (
    0x9, 0xA, 0xB, 0xC, 0xD, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0, 0x1680, 0x2000, 0x2001,
    0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F,
    0x205F, 0x3000)))
# PunctuationNormalizationMapper.punctuation_unicode
DJ_PUNCTUATION_MAP: dict[str, str] = {
    "，": ",", "。": ".", "、": ",", "„": '"', "”": '"', "“": '"',
    "«": '"', "»": '"', "１": '"', "」": '"', "「": '"', "《": '"',
    "》": '"', "´": "'", "∶": ":", "：": ":", "？": "?", "！": "!",
    "（": "(", "）": ")", "；": ";", "–": "-", "—": " - ", "．": ". ",
    "～": "~", "’": "'", "…": "...", "━": "-", "〈": "<", "〉": ">",
    "【": "[", "】": "]", "％": "%", "►": "-",
}
# CleanEmailMapper 默认正则（无 pattern 参数时）
DJ_EMAIL_PATTERN = r"[A-Za-z0-9.\-+_]+@[a-z0-9.\-+_]+\.[a-z]+"


def _rust_char_class(chars) -> str:
    return "[" + "".join(f"\\x{{{ord(c):x}}}" for c in sorted(chars)) + "]"


def native_replace_steps(dj_ops: str, params: dict[str, Any] | None) -> tuple[tuple[str, str], ...] | None:
    """该算子在 Daft 原生表达式下的等价实现：依次执行的 (Rust 正则, 替换串)；无等价实现返回 None。

    只收录能逐条等价于 DJ 的算子：clean_email（默认正则，字符类全为 ASCII 显式列举）、
    whitespace（先按 Python strip() 的字符集去首尾，再把 DJ 的空白字符集换成空格）、
    punctuation（DJ 的逐字符映射，按目标串分组为字符类）。clean_html（selectolax）、clean_links
    （\\b、\\s 与 IGNORECASE 在 Python 与 Rust 正则中的 Unicode 定义不同）、clean_copyright（按行的
    过程式逻辑）、fix_unicode（ftfy）、text_chunk 均无原生等价，原生表达式路径下仍调用 DJ 算子。
    """
    if params:
        return None
    if dj_ops == "clean_email_mapper":
        return ((DJ_EMAIL_PATTERN, ""),)
    if dj_ops == "whitespace_normalization_mapper":
        strip = _rust_char_class(PY_STRIP_WHITESPACES)
        return ((f"^{strip}+|{strip}+$", ""), (_rust_char_class(DJ_VARIOUS_WHITESPACES), " "))
    if dj_ops == "punctuation_normalization_mapper":
        by_target: dict[str, list[str]] = {}
        for src, dst in DJ_PUNCTUATION_MAP.items():
            by_target.setdefault(dst, []).append(src)
        # 目标串都不含映射表里的字符，各组替换互不影响，顺序无关
        return tuple((_rust_char_class(srcs), dst) for dst, srcs in sorted(by_target.items()))
    return None
