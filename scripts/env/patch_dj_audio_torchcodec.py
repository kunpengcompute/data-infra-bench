#!/usr/bin/env python3
"""把 DJ 1.5.2 audio_nmf_snr_filter 里过严的 `torchcodec==0.7` 钉放宽成 `torchcodec`(任意版本)。

为什么(非打地鼠、是对齐 DJ 自身代码):
  DJ 的 audio_nmf_snr_filter 在算子构造时 `LazyLoader.check_packages([..., "torchcodec==0.7"])`
  强制 0.7;但 torchcodec 0.7 在 **aarch64 没有 wheel**、在 x86 又与环境的 **torch 2.12 不兼容**
  (libtorchcodec_core*.so 加载失败)。环境里装的是与 torch 2.12 配套、ARM/x86 都有 wheel 的
  torchcodec 0.14(含 AudioDecoder)。而 DJ 自己的 audio_duration_filter 用的就是不带版本的
  "torchcodec"。这里把 nmf_snr 这一处**对齐成同样不带版本**,让 DJ 用已装的 0.14 解码音频。
  仅放宽一个版本约束,不改任何解码逻辑。幂等,可对每台机/每次 rebuild 重复跑。

在 xdj 环境里运行:python scripts/env/patch_dj_audio_torchcodec.py
"""
from __future__ import annotations

import os
import sys

OLD = '"torchcodec==0.7"'
NEW = '"torchcodec"'
REL = "ops/filter/audio_nmf_snr_filter.py"


def main() -> int:
    try:
        import data_juicer
    except Exception as e:  # noqa: BLE001
        print(f"[patch] 无法 import data_juicer({e});请在装了 DJ 的环境(xdj)里跑")
        return 2
    path = os.path.join(os.path.dirname(data_juicer.__file__), REL)
    if not os.path.isfile(path):
        print(f"[patch] 找不到 {path}(DJ 版本结构变了?)")
        return 2
    src = open(path, encoding="utf-8").read()
    if OLD in src:
        open(path, "w", encoding="utf-8").write(src.replace(OLD, NEW))
        # 失效旧字节码,确保下次 import 用新 .py
        pyc_dir = os.path.join(os.path.dirname(path), "__pycache__")
        for f in os.listdir(pyc_dir) if os.path.isdir(pyc_dir) else []:
            if f.startswith("audio_nmf_snr_filter."):
                os.remove(os.path.join(pyc_dir, f))
        print(f"[patch] OK 已放宽 torchcodec 钉:{path}")
        return 0
    if NEW in src:
        print(f"[patch] 已是放宽状态(无 ==0.7),跳过:{path}")
        return 0
    print(f"[patch] 警告:{path} 里既没有 {OLD} 也没有 {NEW},DJ 源码可能已变;请人工核对")
    return 1


if __name__ == "__main__":
    sys.exit(main())
