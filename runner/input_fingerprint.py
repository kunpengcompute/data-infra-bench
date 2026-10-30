"""输入内容指纹（schema 无关、顺序无关、跨机稳定）。

golden 验收要求每条 core pipeline 的 run 带 `input_fingerprint`（源数据身份指纹，防
「同名不同源」/输入漂移）。canonical media Lance 由 build_media_lance 写 `.mirror.meta.json`
sidecar 携带 `dataset_fingerprint`（content_fingerprint，需 sample_id/rel_path/sha256/bytes
schema）；但 text Lance / 通用 manifest 无该 schema → 用本模块的**通用**指纹：

    sha256( 排序后的「每行 canonical-json 的 sha256」 )

- 顺序无关（先对每行哈希再排序）：只反映内容集合，两机/两引擎同源 → 同指纹。
- schema 无关：canonical-json(sort_keys) 适配任意行结构（文本/文件清单/AD 记录）。
- 跨机稳定：不含 uuid/时间戳/绝对路径（调用方传 rel 内容即可）。

非伪造：完全由真实输入内容推导；输入变一个字节即翻指纹。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping


def _row_hash(row: Any) -> str:
    payload = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def content_fingerprint_generic(rows: Iterable[Mapping[str, Any] | Any]) -> str:
    """通用内容指纹：sha256(排序后每行 sha256)。空输入返回全 0 常量（可辨识、非空）。"""
    per = sorted(_row_hash(r) for r in rows)
    if not per:
        return "0" * 64
    roll = hashlib.sha256()
    for h in per:
        roll.update(h.encode("ascii"))
    return roll.hexdigest()
