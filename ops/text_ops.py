"""
P0 文本算子 stand-in 实现（Daft UDF 路径）。

与 datajuicer_native 的区别：
- daft_ray：本模块函数包在 @daft.func 中，经 Ray 分布式执行
- datajuicer_native：使用官方 data_juicer.ops（非本文件）

语义对齐 volc_to_dj_mapping.csv 中高相似度（≥90）条目。
优化选项（engine_overrides）：
- fuse_mappers：连续 mapper 通过 compose_mapper_chain 合并为单个 UDF
- native_length_filter：length filter 在 pipeline_builder 中用 Daft 表达式实现
"""
from __future__ import annotations

import re
from typing import Callable

from ops.datajuicer_cpu_text_ops import (
    dj_alphanumeric_ok,
    dj_fix_unicode,
    dj_language_id_score,
    dj_punctuation_normalize,
    dj_sentence_split,
    dj_text_length_ok,
    dj_whitespace_normalization,
)

# --- 预编译正则（mapper 热路径）---
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
_COPYRIGHT_RE = re.compile(
    r"(?i)(copyright\s*\(?c\)?|©|\(c\)|all rights reserved)[^\n.]*\.?",
)


def dj_clean_html(s: str) -> str:
    """去除 HTML 标签，以空格替代（不解析 DOM）。"""
    return _HTML_TAG_RE.sub(" ", s)


def dj_clean_links(s: str) -> str:
    """移除 http(s):// 与 www. 开头的 URL 片段。"""
    return _URL_RE.sub("", s)


def dj_clean_email(s: str) -> str:
    """移除 email 形态子串。"""
    return _EMAIL_RE.sub("", s)


def dj_clean_copyright(s: str) -> str:
    """移除版权声明相关句式。"""
    return _COPYRIGHT_RE.sub("", s)


MapperFn = Callable[[str], str]
FilterFn = Callable[[str], bool]


def minhash_lsh_key(text: str, *, num_perm: int = 16, ngram: int = 5, rows_per_band: int = 4) -> str:
    """近似去重的 LSH 桶键（无 datasketch 依赖，纯 python，确定性）。

    词 n-gram shingle → num_perm 个 minhash 签名 → 取首个 band(rows_per_band 行)哈希为单一桶键。
    近似重复文本共享大量 shingle → 同 band → 同键 → groupby 后保留一行。
    单 band 是为 groupby 单键的简化（多 band 需 explode）；exact 重复必同键。
    """
    import hashlib
    words = (text or "").lower().split()
    if len(words) >= ngram:
        shingles = {" ".join(words[i:i + ngram]) for i in range(len(words) - ngram + 1)}
    else:
        shingles = {" ".join(words) or (text or "").lower()}
    sig = []
    for p in range(num_perm):
        mn = min(int(hashlib.md5((str(p) + "|" + s).encode("utf-8")).hexdigest(), 16) for s in shingles)
        sig.append(mn)
    band = tuple(sig[:rows_per_band])
    return hashlib.md5(repr(band).encode("utf-8")).hexdigest()[:16]

# dj_ops 名称 → 可调用实现（与 registry.OPERATOR_CATALOG 键一致）
MAPPER_REGISTRY: dict[str, MapperFn] = {
    "clean_html_mapper": dj_clean_html,
    "clean_links_mapper": dj_clean_links,
    "whitespace_normalization_mapper": dj_whitespace_normalization,
    "punctuation_normalization_mapper": dj_punctuation_normalize,
    "fix_unicode_mapper": dj_fix_unicode,
    "clean_email_mapper": dj_clean_email,
    "clean_copyright_mapper": dj_clean_copyright,
    "sentence_split_mapper": dj_sentence_split,
    "text_chunk_mapper": dj_sentence_split,
}


def compose_mapper_chain(dj_ops_list: list[str]) -> MapperFn:
    """
    将多个 mapper 合成一个函数，供单个 @daft.func 调用。

    目的：减少 Ray stage 数（5 段 UDF → 1 段），降低调度与序列化开销。
    顺序与 pipeline 中 mapper 顺序一致。
    """
    fns = [MAPPER_REGISTRY[op] for op in dj_ops_list]

    def fused(s: str) -> str:
        for fn in fns:
            s = fn(s)
        return s

    return fused


def make_text_length_filter(*, min_len: int = 5, max_len: int = 100_000) -> FilterFn:
    """工厂：返回逐行长度 filter（Python UDF 路径用）。"""

    def _filter(s: str) -> bool:
        return dj_text_length_ok(s, min_len=min_len, max_len=max_len)

    return _filter


def make_alphanumeric_filter(*, min_ratio: float = 0.3) -> FilterFn:
    """工厂：字母数字占比 filter。"""

    def _filter(s: str) -> bool:
        return dj_alphanumeric_ok(s, min_ratio=min_ratio)

    return _filter


def make_language_id_score_filter(
    *, lang: str | None = None, min_score: float = 0.8
) -> FilterFn:
    """工厂：语种识别置信度 filter。"""

    def _filter(s: str) -> bool:
        return dj_language_id_score(s, lang=lang, min_score=min_score)

    return _filter


def make_character_repetition_filter(*, max_ratio: float = 0.6, ngram: int = 1) -> FilterFn:
    """字符重复率过滤：最高频字符/ngram 占比不超过 max_ratio。"""

    def _filter(s: str) -> bool:
        if not s:
            return False
        n = max(int(ngram), 1)
        units = [s[i : i + n] for i in range(0, max(len(s) - n + 1, 0))]
        if not units:
            return False
        from collections import Counter

        most = Counter(units).most_common(1)[0][1]
        return (most / len(units)) <= max_ratio

    return _filter


def make_words_num_filter(*, min_num: int = 1, max_num: int = 100_000) -> FilterFn:
    """词数过滤：按空白切词，保留闭区间 [min_num, max_num]。"""

    def _filter(s: str) -> bool:
        n = len((s or "").split())
        return min_num <= n <= max_num

    return _filter
