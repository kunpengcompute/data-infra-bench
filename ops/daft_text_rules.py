"""Equivalent Daft regex replacements for default Data-Juicer text options."""
from typing import Any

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
