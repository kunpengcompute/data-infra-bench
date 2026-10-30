"""
Data-Juicer 官方文本算子的 Daft UDF 适配层。

用于公平对照：Daft+Ray 与 datajuicer_native 都执行同一套 DJ 算子逻辑，
差异只落在执行框架与数据源上。
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from paths import dj_source_root


def _ensure_data_juicer_importable() -> None:
    """pip 包优先（deploy/benchmark_env_pins.yml 钉 py-data-juicer 1.5.2），源码树仅兜底。

    源码树优先会让缺 pip DJ 的机器（ARM xdj）悄悄换成版本未知的 vendored 代码，
    与 pip 环境的机器跑的不是同一份实现 → 跨架构对比失效。同 runner/dj_native.py 口径。
    """
    try:
        import data_juicer  # noqa: F401
        return
    except ImportError:
        pass
    dj_root = dj_source_root()
    if dj_root is not None:
        if str(dj_root) not in sys.path:
            sys.path.insert(0, str(dj_root))
        return
    raise RuntimeError(
        "data-juicer 不可导入：未装 pip 包 py-data-juicer(pin=1.5.2)，也找不到源码树。"
        "候选见 paths.dj_source_root()。正解是按 deploy/benchmark_env_pins.yml 装 pip 包。"
    )


@lru_cache(maxsize=8)
def _nltk_model_key(lang: str) -> str:
    _ensure_data_juicer_importable()
    from data_juicer.utils.model_utils import prepare_model
    from data_juicer.utils.nltk_utils import patch_nltk_pickle_security

    patch_nltk_pickle_security()
    return prepare_model(model_type="nltk", lang=lang)


@lru_cache(maxsize=1)
def _fasttext_model_key() -> str:
    _ensure_data_juicer_importable()
    from data_juicer.utils.model_utils import prepare_model

    return prepare_model(model_type="fasttext")


@lru_cache(maxsize=8)
def _kenlm_model_keys(lang: str) -> tuple[str, str]:
    """DJ perplexity 同款：按语言准备 sentencepiece 分词器 + kenlm 语言模型。"""
    _ensure_data_juicer_importable()
    from data_juicer.utils.model_utils import prepare_model

    sp_key = prepare_model(model_type="sentencepiece", lang=lang)
    kl_key = prepare_model(model_type="kenlm", lang=lang)
    return sp_key, kl_key


@lru_cache(maxsize=1)
def _various_whitespaces() -> frozenset[str]:
    _ensure_data_juicer_importable()
    from data_juicer.ops.common.special_characters import VARIOUS_WHITESPACES

    return frozenset(VARIOUS_WHITESPACES)


def dj_official_sentence_split(s: str, *, lang: str = "en") -> str:
    """DJ 官方 sentence_split_mapper 逻辑：NLTK tokenizer + '\\n' 拼接。"""
    _ensure_data_juicer_importable()
    from data_juicer.ops.common import get_sentences_from_document
    from data_juicer.utils.model_utils import get_model

    model = get_model(_nltk_model_key(lang))
    return get_sentences_from_document(
        s,
        model_func=model.tokenize if model else None,
    )


def dj_official_whitespace_normalization(s: str) -> str:
    """DJ 官方 whitespace_normalization_mapper 逻辑。"""
    text = s.strip()
    spaces = _various_whitespaces()
    return "".join(char if char not in spaces else " " for char in text)


def _target_langs(lang: str | Iterable[str] | None) -> list[str] | None:
    if not lang:
        return None
    if isinstance(lang, str):
        return [lang]
    return list(lang)


def dj_official_language_id_score(
    s: str,
    *,
    lang: str | Iterable[str] | None = None,
    min_score: float = 0.8,
) -> bool:
    """DJ 官方 language_id_score_filter 逻辑：fastText 预测 + 分数阈值。"""
    _ensure_data_juicer_importable()
    from data_juicer.utils.model_utils import get_model

    model = get_model(_fasttext_model_key())
    if model is None:
        raise ValueError("Data-Juicer fastText language-id model is not loaded.")

    pred = model.predict(s.lower().replace("\n", " "))
    lang_id = pred[0][0].replace("__label__", "")
    lang_score = float(pred[1][0])
    targets = _target_langs(lang)
    if targets and lang_id not in targets:
        return False
    return lang_score >= float(min_score)


def dj_official_perplexity(
    s: str,
    *,
    lang: str = "en",
    max_ppl: float = 1500.0,
    **_: object,
) -> bool:
    """DJ 官方 perplexity_filter 逻辑：sentencepiece 分词 + KenLM 困惑度阈值。

    与 data_juicer PerplexityFilter 对齐：用 SentencePiece 把文本切成 piece，
    逐行 kenlm.score 累计 log10 概率，ppl = 10^(-logits/length)，keep 当
    ppl <= max_ppl。纯 CPU 负载（KenLM 查表 + SIMD），跨架构敏感。
    """
    _ensure_data_juicer_importable()
    from data_juicer.utils.model_utils import get_model

    if s is None or not str(s).strip():
        return False
    sp_key, kl_key = _kenlm_model_keys(lang)
    tokenizer = get_model(sp_key)
    kenlm_model = get_model(kl_key)
    if kenlm_model is None:
        raise ValueError("Data-Juicer KenLM perplexity model is not loaded.")

    text = str(s)
    words = tokenizer.encode_as_pieces(text) if tokenizer is not None else text.split()
    join_text = " ".join(words)
    logits, length = 0.0, 0
    for line in join_text.splitlines():
        logits += kenlm_model.score(line)
        length += len(line.split()) + 1
    ppl = (10.0 ** (-logits / length)) if length else 0.0
    return ppl <= float(max_ppl)


# 真实 BGE 句向量（CPU BLAS workload）；与 official 真算子同走 official 开关。
from ops.vectorize_ops import dj_bge_vectorize_real

OFFICIAL_TEXT_MAPPERS = {
    "sentence_split_mapper": dj_official_sentence_split,
    "whitespace_normalization_mapper": dj_official_whitespace_normalization,
    "bge_vectorize_mapper": dj_bge_vectorize_real,
}

OFFICIAL_TEXT_FILTERS = {
    "language_id_score_filter": dj_official_language_id_score,
    "perplexity_filter": dj_official_perplexity,
}
