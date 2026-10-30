"""Daft 原生表达式的版本兼容封装。

同一业务语义在不同 Daft 版本里可能挂在 ``expr.xxx`` 或 ``expr.str.xxx`` 下；
这里按顺序尝试，全部落在 Rust 原生表达式上，不引入 Python UDF。
"""
from __future__ import annotations

from typing import Any

import daft


def column_names(df: daft.DataFrame) -> list[str]:
    schema = df.schema()
    names = getattr(schema, "column_names", None)
    if callable(names):
        names = names()
    if names is not None:
        return list(names)
    return list(schema.names())


def regexp_replace(expr: Any, pattern: str, replacement: str) -> Any:
    for build in (
        lambda: expr.regexp_replace(pattern, replacement),
        lambda: expr.str.replace(pattern, replacement, regex=True),
        lambda: expr.str.regexp_replace(pattern, replacement),
    ):
        try:
            return build()
        except (AttributeError, TypeError):
            pass
    raise AttributeError("Daft release has no native regexp_replace expression")


def lower(expr: Any) -> Any:
    for build in (lambda: expr.lower(), lambda: expr.str.lower()):
        try:
            return build()
        except (AttributeError, TypeError):
            pass
    raise AttributeError("Daft release has no native lower expression")


def strip(expr: Any) -> Any:
    for build in (lambda: expr.strip(), lambda: expr.str.strip()):
        try:
            return build()
        except (AttributeError, TypeError):
            pass
    # Rust regex fallback，仍然不是 Python UDF。
    return regexp_replace(expr, r"^\s+|\s+$", "")


def hash64(expr: Any) -> Any:
    """固定版本优先 xxhash；API 不同则使用 Daft 原生稳定 hash。"""
    attempts = (
        lambda: expr.hash(seed=0, hash_function="xxhash3_64"),
        lambda: expr.hash(hash_function="xxhash3_64"),
        lambda: expr.hash(seed=0),
        lambda: expr.hash(0),
        lambda: expr.hash(),
    )
    for build in attempts:
        try:
            return build()
        except (AttributeError, TypeError):
            pass
    raise AttributeError("Daft release has no native hash expression")
