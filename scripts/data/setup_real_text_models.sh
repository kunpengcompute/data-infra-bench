#!/usr/bin/env bash
set -euo pipefail

# Phase-1 文本「完全仿真」真算子(纯 CPU)的依赖与模型预热。
#
# 覆盖：language_id(fastText lid.176.bin) / perplexity(KenLM+SentencePiece) / bge_vectorize(all-MiniLM-L6-v2)。
# 模型落到 DATA_JUICER_MODELS_CACHE（默认 $HOME/.cache/data_juicer/models），已存在的文件不重复下载。
# 这些都是 CPU 负载(查表 + BLAS/SIMD)，是 ARM vs x86 跨架构对比的有效 workload。
#
# 用法(需要 HTTP 代理时先 export)：
#   export http_proxy=http://<proxy> https_proxy=http://<proxy>
#   bash scripts/data/setup_real_text_models.sh [lang]      # lang 默认 en
#
# 跑完应打印 "ALL REAL TEXT MODELS READY"。

LANG_CODE="${1:-en}"
# 默认用本地已缓存的 all-MiniLM-L6-v2（离线）；本地另有 BGE 传 BGE_MODEL 覆盖。
EMB_MODEL="${BGE_MODEL:-all-MiniLM-L6-v2}"
# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi
PIP=(python3 -m pip install "${PIP_ARGS[@]}")
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "== 1) pip 依赖 =="
# sentence-transformers<5：v5 multimodal base 会 import torchcodec(仅支持 ffmpeg4-7)，本机
# ffmpeg 8 + CUDA 版 torch → import 直接崩(vectorize UDF 挂)；文本嵌入 .encode() 在 <5 完全可用。
# transformers>=4.41,<4.50：>=4.50/5.x 默认 meta-device 懒建权重→SentenceTransformer .to("cpu")
# 报 "Cannot copy out of meta tensor"(新版忽略 low_cpu_mem_usage=False)；<4.50 直接落 CPU。
"${PIP[@]}" sentencepiece fasttext-wheel 'sentence-transformers<5' 'transformers>=4.41,<4.50'

echo "== 2) kenlm(可能需源码编译) =="
if python3 -c "import kenlm" 2>/dev/null; then
  echo "  kenlm 已可用"
else
  if ! "${PIP[@]}" kenlm; then
    echo "  !! kenlm pip 安装失败(多半缺 boost/cmake/eigen 编译依赖)。"
    echo "  !! openEuler/CentOS 试: yum install -y cmake boost-devel eigen3-devel gcc-c++"
    echo "  !! 装好后重跑本脚本。"
    exit 3
  fi
fi

echo "== 2.5) 预取 DJ kenlm/sp 模型(curl -k 下载,放进本地缓存) =="
# DJ 内部用 urllib 下模型，需自定义 TLS 信任的网络下会 CERTIFICATE_VERIFY_FAILED。
# 这里用 curl -k 预取，落到 DATA_JUICER_MODELS_CACHE，prepare_model 即离线命中。
MC="${DATA_JUICER_MODELS_CACHE:-$HOME/.cache/data_juicer/models}"
mkdir -p "$MC"
PX="${https_proxy:-${http_proxy:-}}"
for f in "${LANG_CODE}.sp.model" "${LANG_CODE}.arpa.bin"; do
  if [ -s "$MC/$f" ]; then echo "  本地已有 $f"; continue; fi
  echo "  取 $f ..."
  curl -fkL ${PX:+-x "$PX"} --retry 5 -o "$MC/$f" \
       "https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/data_juicer/models/$f" \
    || curl -fkL ${PX:+-x "$PX"} --retry 5 -o "$MC/$f" \
       "https://hf-mirror.com/edugp/kenlm/resolve/main/wikipedia/$f" \
    || { echo "  !! $f 两个源都下载失败"; exit 4; }
  ls -la "$MC/$f"
done

echo "== 2.6) 预取 fastText 语言识别模型与句向量模型 =="
if [ -s "$MC/lid.176.bin" ]; then
  echo "  本地已有 lid.176.bin"
else
  curl -fL ${PX:+-x "$PX"} --retry 5 -o "$MC/lid.176.bin" \
       "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin" \
    || { echo "  !! lid.176.bin 下载失败"; exit 4; }
fi
if [ -d "$MC/$EMB_MODEL" ]; then
  echo "  本地已有 $EMB_MODEL"
elif [ "$EMB_MODEL" = "all-MiniLM-L6-v2" ]; then
  # 只取 sentence-transformers 加载所需文件（约 88 MB），不取 onnx/openvino/tf 等格式
  python3 scripts/data/hf_snapshot_download.py sentence-transformers/all-MiniLM-L6-v2 --repo-type model \
    --local-dir "$MC/$EMB_MODEL" --include '*.json' --include '*.txt' --include 'model.safetensors' \
    --include '1_Pooling/*' || { echo "  !! $EMB_MODEL 下载失败"; exit 4; }
else
  echo "  !! 本地缺 $MC/$EMB_MODEL；非默认模型须自行放入该目录"; exit 4
fi

echo "== 3) 校验本地模型(从仓库根运行) =="
LANG_CODE="$LANG_CODE" EMB_MODEL="$EMB_MODEL" python3 - <<'PY'
import os
lang = os.environ.get("LANG_CODE", "en")
emb = os.environ.get("EMB_MODEL", "all-MiniLM-L6-v2")

from data_juicer.utils.model_utils import prepare_model, get_model

fk = prepare_model(model_type="fasttext")
assert get_model(fk) is not None, "fasttext lid 未加载(检查本地 lid.176.bin)"
print("OK fasttext lid (local)")

sp_key = prepare_model(model_type="sentencepiece", lang=lang)
kl_key = prepare_model(model_type="kenlm", lang=lang)
assert get_model(kl_key) is not None, "kenlm 未加载"
print(f"OK kenlm+sentencepiece ({lang})")

from ops.vectorize_ops import dj_bge_vectorize_real, _resolve_model_path
print("emb resolved ->", _resolve_model_path(emb))
print("OK embedding:", dj_bge_vectorize_real("hello world", model_name=emb))

print("ALL REAL TEXT MODELS READY")
PY

echo "== done =="
