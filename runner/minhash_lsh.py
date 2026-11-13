"""Daft 原生 MinHash-LSH 近似去重（零 Python UDF），语义对齐 DJ document_minhash_deduplicator。

五步（与业务流程图一一对应，前四步在此，第五步“写入湖”由调用方的 sink 完成）：
  ① MinHash：按 DJ 规则切词（转小写、只按空格切、丢空词）→ num_hashes 维签名（Daft 原生 minhash）
  ② LSH 分桶：签名切成 bands 段，每段 hash 成桶键（原生 list slice + hash，各段 union_all）
  ③ 分组与关联：取桶内最小 ID，并沿“同桶”关系迭代传播到收敛 → 每个连通分量的最小 ID
  ④ 过滤相似文本：只保留“自己就是分量最小 ID”的文档

与 DJ 对齐的口径（同一份参数、同一批输入时保留集合应一致）：
  - 切词：DJ split_on_whitespace 只按空格切、丢空词，换行/制表符算在词里；Daft minhash 也只按
    空格切但不丢空词，故先把连续空格收成一个、去掉首尾空格，两边词序列相同。
  - 保留谁：ID 取输入顺序（DJ 用样本下标），每个分量留最早的一条。
  - 保留规则：DJ 用并查集把同桶样本合成连通分量；这里用“最小 ID 传播”求同一个连通分量。
  - 不足 window_size 个词：DJ 切不出 shingle，compute_hash 对空数组取 min 抛错，样本被 DJ 的
    skip_op_error 丢弃；这里显式丢弃同一批样本，不依赖异常。
不对齐的只有哈希族：DJ 用 sha1 低 32 位 + RandomState(42) 置换，Daft 用自身的置换。签名逐位
不同，相似度落在 LSH 阈值附近的文本对可能一边判重、一边不判；远离阈值的结果一致。
"""
from __future__ import annotations

import os

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:  # 参数校验不依赖 daft：DJ 环境与无 daft 的 .venv 单测也要能导入本模块
    import daft

TOKENS_COL = "_minhash_tokens_text"
SIGNATURE_COL = "minhash_signature"
REP_COL = "component_rep"


def max_propagation_rounds(num_docs: int) -> int:
    """指针跳跃让收敛轮数随分量直径对数增长；给足余量后仍未收敛说明实现或数据异常，报错而不输出半收敛结果。"""
    return 32 + 4 * max(1, int(num_docs)).bit_length()


@dataclass(frozen=True)
class MinHashLSHParams:
    num_hashes: int = 64
    bands: int = 8
    ngram_size: int = 5
    seed: int = 1

    def __post_init__(self) -> None:
        if self.num_hashes <= 0 or self.bands <= 0 or self.num_hashes % self.bands:
            raise ValueError(
                f"num_hashes({self.num_hashes}) must be positive and divisible by bands({self.bands})")
        if self.ngram_size <= 0:
            raise ValueError(f"ngram_size must be positive, got {self.ngram_size}")

    @property
    def rows_per_band(self) -> int:
        return self.num_hashes // self.bands

    @classmethod
    def from_dj_params(cls, params: Mapping[str, Any] | None) -> "MinHashLSHParams":
        """从 DJ document_minhash_deduplicator 的参数名构造，两引擎共用一份 task params。

        只接受本实现真正支持的语义；DJ 有而这里没有的选项显式拒绝，不静默忽略。
        """
        p = dict(params or {})
        tokenization = p.pop("tokenization", "space")
        if tokenization != "space":
            raise ValueError(f"only tokenization='space' is supported natively, got {tokenization!r}")
        if p.pop("lowercase", True) is not True:
            raise ValueError("native MinHash-LSH always lowercases; lowercase=False is unsupported")
        if p.pop("ignore_pattern", None) is not None:
            raise ValueError("ignore_pattern is unsupported by the native MinHash-LSH dedup")
        # 显式给出 band 切分时 DJ 不再用 jaccard_threshold 推导参数，这里同样不使用。
        p.pop("jaccard_threshold", None)
        num_hashes = int(p.pop("num_permutations", cls.num_hashes))
        bands = int(p.pop("num_bands", cls.bands))
        rows = p.pop("num_rows_per_band", None)
        if rows is not None and int(rows) * bands != num_hashes:
            raise ValueError(
                f"num_bands({bands}) * num_rows_per_band({rows}) must equal num_permutations({num_hashes})")
        out = cls(num_hashes=num_hashes, bands=bands,
                  ngram_size=int(p.pop("window_size", cls.ngram_size)), seed=int(p.pop("seed", cls.seed)))
        if p:
            raise ValueError(f"unsupported MinHash-LSH params: {sorted(p)}")
        return out

    def as_dict(self) -> dict[str, int]:
        return {"num_hashes": self.num_hashes, "bands": self.bands,
                "rows_per_band": self.rows_per_band, "ngram_size": self.ngram_size, "seed": self.seed}


def dj_space_tokens_text(expr: Any) -> Any:
    """DJ space 切词的 Daft 原生等价：转小写、连续空格收成一个、去首尾空格（只动空格）。"""
    from runner.native_expr import lower, regexp_replace

    return regexp_replace(regexp_replace(lower(expr), r" +", " "), r"^ | $", "")


def minhash_lsh_dedup(df: "daft.DataFrame", *, id_col: str, text_col: str,
                      params: MinHashLSHParams) -> tuple["daft.DataFrame", dict[str, Any]]:
    """返回 (保留下来的行, 分段计时与诊断)。行 = 原有列 + minhash_signature / component_rep。

    id_col 必须唯一且可比较；每个近重复连通分量保留 id 最小的一条。
    这里有多次物化（传播要多轮读签名/分桶表，不物化会每轮重算上游整条清洗链），
    其 wall time 不在调用方的末尾物化里，必须由调用方计入总耗时：stats["eager_total_s"]。
    """
    from daft import col, lit

    from runner.native_expr import hash64

    t_start = time.perf_counter()
    # 上游清洗链在此第一次真正执行；单独计时，避免把它算进 MinHash
    upstream = df.collect()
    rows_in = upstream.count_rows()
    t_upstream = time.perf_counter()

    # ① MinHash（不足 ngram_size 个词的文本先剔除，见模块说明）
    tokens = dj_space_tokens_text(col(text_col))
    signed = (
        upstream.with_column(TOKENS_COL, tokens)
        .where(col(TOKENS_COL).regexp_count(r"[^ ]+") >= lit(params.ngram_size))
        .with_column(SIGNATURE_COL, col(TOKENS_COL).minhash(
            num_hashes=params.num_hashes, ngram_size=params.ngram_size,
            seed=params.seed, hash_function="xxhash3_64"))
        .exclude(TOKENS_COL)
        .collect()
    )
    rows_hashed = signed.count_rows()
    t_signed = time.perf_counter()

    # ② LSH 分桶。Python 循环只展开固定计划，不处理数据。
    rows = params.rows_per_band
    band_frames = [
        signed.select(id_col, SIGNATURE_COL)
        .with_column("band_idx", lit(band))
        .with_column("band_hash", hash64(col(SIGNATURE_COL).slice(band * rows, (band + 1) * rows)))
        .select(id_col, "band_idx", "band_hash")
        for band in range(params.bands)
    ]
    buckets = band_frames[0]
    for frame in band_frames[1:]:
        buckets = buckets.union_all(frame)
    buckets = buckets.collect()
    t_buckets = time.perf_counter()

    # ③ 分组与关联
    if os.environ.get("VOLC_DEDUP_NATIVE_PROPAGATION", "0") == "1":   # 仅显式=1启用；默认保持当前Ray执行器
        # 传播改在子进程里用 Daft 本地 native runner 执行（算法相同），见 runner/native_propagation.py
        from runner.native_propagation import propagate_in_native_subprocess
        labels, propagation = propagate_in_native_subprocess(
            buckets, signed.select(col(id_col), col(id_col).alias(REP_COL)).collect(), id_col,
            num_docs=rows_hashed)
    else:
        labels, propagation = propagate_min_labels(
            buckets, signed.select(col(id_col), col(id_col).alias(REP_COL)), id_col, num_docs=rows_hashed)
        propagation = {**propagation, "propagation_backend": "current_runner"}  # 与上游同一个 runner（正式运行为 Ray）
    t_end = time.perf_counter()

    stats = {
        "upstream_materialize_s": t_upstream - t_start,
        "minhash_signature_s": t_signed - t_upstream,
        "lsh_buckets_s": t_buckets - t_signed,
        "component_propagation_s": t_end - t_buckets,
        "eager_total_s": t_end - t_start,
        "t_start": t_start,
        "t_end": t_end,
        "rows_in": rows_in,
        "rows_too_short_dropped": rows_in - rows_hashed,
        "params": params.as_dict(),
        **propagation,
    }

    # ④ 过滤相似文本
    return signed.join(labels, on=id_col, how="inner").where(col(id_col) == col(REP_COL)), stats


def propagate_min_labels(buckets: "daft.DataFrame", labels: "daft.DataFrame", id_col: str, *,
                         num_docs: int) -> tuple["daft.DataFrame", dict[str, Any]]:
    """求每个文档所在连通分量的最小 ID（“同桶”即相连）。

    每轮两步：(a) 桶内最小标签回写给桶内每个文档；(b) 指针跳跃：标签换成“标签所指文档的标签”。
    只有 (a) 时一条长链每轮只前进一跳，轮数等于链长；加上 (b) 后轮数随直径对数增长。
    标签始终是同分量内的某个 ID 且只减不增，故必收敛；不动点上同一分量标签处处相等 = 分量最小 ID，
    与 DJ 的并查集（每桶 union 到桶内最小下标）给出同一划分、同一代表。
    """
    from daft import col

    limit = max_propagation_rounds(num_docs)
    changed_per_round: list[int] = []
    for _ in range(limit):
        bucket_min = (
            buckets.join(labels, on=id_col, how="inner")
            .groupby("band_idx", "band_hash")
            .agg(col(REP_COL).min().alias("bucket_rep"))
        )
        spread = (
            buckets.join(bucket_min, on=["band_idx", "band_hash"], how="inner")
            .groupby(id_col)
            .agg(col("bucket_rep").min().alias(REP_COL))
            .collect()
        )
        jumped = (
            spread.join(spread.select(col(id_col).alias(REP_COL), col(REP_COL).alias("_rep_of_rep")),
                        on=REP_COL, how="inner")
            .select(col(id_col), col("_rep_of_rep").alias(REP_COL))
            .collect()
        )
        changed = (
            jumped.join(labels.select(col(id_col), col(REP_COL).alias("_prev_rep")), on=id_col)
            .where(col(REP_COL) != col("_prev_rep"))
            .count_rows()
        )
        changed_per_round.append(changed)
        labels = jumped
        if changed == 0:
            return labels, {"propagation_rounds": len(changed_per_round),
                            "propagation_changed_per_round": changed_per_round}
    raise RuntimeError(
        f"MinHash-LSH label propagation did not converge in {limit} rounds for {num_docs} docs; "
        f"labels changed per round: {changed_per_round[-8:]} (last 8)")
