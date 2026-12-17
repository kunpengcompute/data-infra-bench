#!/usr/bin/env bash
set -euo pipefail

# 本地验证 venv：复用系统已装的 cv2/lance/ray/pyarrow/numpy（--system-site-packages），
# 加 pytest + PDF 依赖，本地真跑算子单测（纯函数，不需 daft）。
#
# 用途：本地先验证算子逻辑，再在 benchmark 主机上用真实数据跑 daft 全链路。
# daft 全链路 smoke / 性能在完整环境中运行（见 deploy/）。
#
# 用法：bash scripts/env/setup_dev_venv.sh

cd "$(dirname "$0")/../.."
# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi

python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -q "${PIP_ARGS[@]}" \
  pytest pdfplumber reportlab pdf2image pytesseract

echo "== 本地算子单测 =="
.venv/bin/python -m pytest tests/ -q

echo ""
echo "OK 本地验证就绪。"
echo "  跑单测：  .venv/bin/python -m pytest tests/ -q"
echo "  daft 全链路 smoke / 真实数据性能：在 benchmark 主机上运行（见 docs/ 与 deploy/）。"
