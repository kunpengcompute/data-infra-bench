"""
Vendored CPU 文本算子（无 data-juicer 包依赖）。

来源：test_cases/daft 中的 stand-in 实现。
被 ops/text_ops.py 与 registry 引用；保证 Daft 路径在无 DJ 安装时仍可跑通。
"""
from __future__ import annotations

import re
import unicodedata

# 连续空白压缩为单空格
_WS_RE = re.compile(r"\s+")


def dj_whitespace_normalization(s: str) -> str:
    """空白标准化：连续 \\s+ → 单空格，首尾 trim。"""
    return _WS_RE.sub(" ", s).strip()


def dj_punctuation_normalize(s: str) -> str:
    """弯引号、长破折号等替换为 ASCII 近似字符。"""
    trans = str.maketrans(
        {
            "\u201c": '"',
            "\u201d": '"',
            "\u2018": "'",
            "\u2019": "'",
            "\u2013": "-",
            "\u2014": "-",
        }
    )
    return s.translate(trans)


def dj_fix_unicode(s: str) -> str:
    """Unicode NFKC 规范化。"""
    return unicodedata.normalize("NFKC", s)


def dj_text_length_ok(s: str, *, min_len: int, max_len: int) -> bool:
    """长度 filter 谓词：闭区间 [min_len, max_len]。"""
    n = len(s)
    return min_len <= n <= max_len


def dj_alphanumeric_ok(s: str, *, min_ratio: float) -> bool:
    """字母数字字符占比是否 ≥ min_ratio。"""
    if not s:
        return False
    alnum = sum(1 for c in s if c.isalnum())
    return (alnum / len(s)) >= min_ratio


# --- sentence_split_mapper stand-in ---
# DJ 使用 NLTK sentence tokenizer。
# stand-in 用正则实现，无需 NLTK 依赖；语义等价（基于句子结束标点切分）。

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？\n])\s+")


def dj_sentence_split(s: str, *, lang: str = "en") -> str:
    """句子切分：基于结束标点 + 换行符拆分，重组为 \\n\\n 分隔的段落。

    DJ 原算子通过 get_sentences_from_document 拆分后重新拼接，
    stand-in 用正则近似，保证相同的调用签名与 CPU 特征。
    """
    if not s or not s.strip():
        return s
    parts = _SENT_SPLIT_RE.split(s)
    return "\n\n".join(p.strip() for p in parts if p.strip())


# --- language_id_score_filter stand-in ---
# DJ 使用 fasttext-langdetect 模型，按语言+置信度过滤。
# stand-in 使用字符集启发式 + 模拟置信度评分（CPU 计算量近似）。

# 常见语言的 Unicode 字符范围概要
_LANG_PROFILES: dict[str, tuple[str, str]] = {
    "en": ("a-zA-Z", "Latin"),
    "zh": ("\\u4e00-\\u9fff", "CJK"),
    "ja": ("\\u3040-\\u309f\\u30a0-\\u30ff", "Kana"),
    "ko": ("\\uac00-\\ud7af", "Hangul"),
    "ar": ("\\u0600-\\u06ff", "Arabic"),
    "ru": ("\\u0400-\\u04ff", "Cyrillic"),
}

_LANG_CHAR_RE = {
    code: re.compile(rf"[{rng}]") for code, (rng, _) in _LANG_PROFILES.items()
}


def dj_language_id_score(s: str, *, lang: str | None = None, min_score: float = 0.8) -> bool:
    """语种识别 + 置信度过滤 stand-in。

    启发式方法：
    1. 统计各语种字符集命中占比
    2. 最高占比语种作为预测 lang
    3. 最高占比作为置信度
    4. 过滤：predicted_lang ∈ target_langs 且 confidence ≥ min_score

    与 DJ fasttext 路径计算特征相似（字符串扫描 + 统计），
    但无模型依赖。
    """
    if not s or not s.strip():
        return False

    total = len(s)
    scores: dict[str, float] = {}
    for code, pat in _LANG_CHAR_RE.items():
        hits = len(pat.findall(s))
        scores[code] = hits / total if total > 0 else 0.0

    if not scores:
        return False

    best_lang = max(scores, key=lambda k: scores[k])
    confidence = scores[best_lang]

    # 若指定了目标语言，则要求匹配
    if lang is not None:
        target_langs = [lang] if isinstance(lang, str) else lang
        if best_lang not in target_langs:
            return False

    return confidence >= min_score
