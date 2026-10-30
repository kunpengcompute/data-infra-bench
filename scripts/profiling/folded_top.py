#!/usr/bin/env python3
"""
把 py-spy `--format raw`(折叠栈)压成干净可粘贴的 top 叶子函数表。

py-spy 折叠栈每行 = "frame;frame;...;leaf  count",其中 Ray 的进程帧会带整条超长
命令行(raylet --xxx ...),直接 sort 没法读。本工具:剥掉 `process NNN:"..."` 进程标签、
把 `func (path/file.py:line)` 收成 `func (file.py)`,按**叶子函数**聚合样本数,出 top-N + 占比。
叶子函数=CPU 当时真正在执行的地方,最能回答"CPU 花在哪"。

用法:
    python scripts/profiling/folded_top.py /tmp/video_ffmpeg_wrapped_bench_x86_64.folded
    python scripts/profiling/folded_top.py f1.folded f2.folded --top 25   # 多文件合并
"""
from __future__ import annotations

import argparse
import collections
import os
import re

_PROC = re.compile(r'^process \d+:')
_FUNC_LOC = re.compile(r'^(.*) \((.+?)(?::\d+)?\)$')


def clean_frame(frame: str) -> str | None:
    frame = frame.strip()
    if not frame or _PROC.match(frame):
        return None  # Ray 进程命令行标签,丢弃
    m = _FUNC_LOC.match(frame)
    if m:
        return f"{m.group(1)} ({os.path.basename(m.group(2))})"
    return frame  # 形如 "0x7f.. (libc.so.6)" 或裸符号


def leaf_of(stack: str) -> str | None:
    for f in reversed(stack.split(';')):
        c = clean_frame(f)
        if c:
            return c
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="py-spy 折叠栈 → top 叶子函数(可粘贴)")
    ap.add_argument("files", nargs="+", help="py-spy --format raw 输出文件")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    agg: collections.Counter[str] = collections.Counter()
    total = 0
    for fn in args.files:
        with open(fn, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                i = line.rfind(" ")
                if i < 0:
                    continue
                try:
                    cnt = int(line[i + 1:])
                except ValueError:
                    continue
                stack = line[:i]
                total += cnt
                leaf = leaf_of(stack)
                if leaf:
                    agg[leaf] += cnt

    if not total:
        print("(no samples)")
        return
    print(f"# top {args.top} 叶子函数 / 总样本 {total}  ({', '.join(os.path.basename(f) for f in args.files)})")
    print(f"{'pct':>6}  {'samples':>8}  function")
    for leaf, c in agg.most_common(args.top):
        print(f"{c / total * 100:5.1f}%  {c:8d}  {leaf}")


if __name__ == "__main__":
    main()
