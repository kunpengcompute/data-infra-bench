#!/usr/bin/env bash
set -euo pipefail

# P2 PDF 真算子(纯 CPU)依赖:python 包 + 系统包(poppler / tesseract)。
# 用法:
#   bash scripts/data/setup_real_pdf.sh
# 跑完打印各依赖 OK/MISS;OCR 需 poppler-utils + tesseract,缺则 pdf_ocr 按口径 loud fail。

# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi
PIP=(python3 -m pip install "${PIP_ARGS[@]}")

echo "== 1) python 包(pdfplumber 抽文本/表格, pdf2image+pytesseract OCR) =="
"${PIP[@]}" pdfplumber pdf2image pytesseract

echo "== 2) poppler(pdftoppm) + tesseract(OCR) 二进制 =="
if command -v pdftoppm >/dev/null && command -v tesseract >/dev/null; then
  echo "  poppler + tesseract 已就绪"
else
  # conda-forge 优先:装进当前 env bin(免动系统 yum,Ray worker 同 env 可见);失败回退 yum/apt。
  ( command -v conda >/dev/null && conda install -c conda-forge -y poppler tesseract ) \
    || yum install -y poppler-utils tesseract 2>/dev/null \
    || apt-get install -y poppler-utils tesseract-ocr 2>/dev/null \
    || {
      echo "  !! 自动装失败。手动任选其一:"
      echo "  !!   conda install -c conda-forge -y poppler tesseract   (推荐,有 conda)"
      echo "  !!   openEuler/CentOS: yum install -y poppler-utils tesseract"
      echo "  !!   Debian/Ubuntu:    apt-get install -y poppler-utils tesseract-ocr"
      echo "  !! 装不上则 pdf_ocr 自动 honest-skip(parse/table 仍真跑)。"
    }
fi

echo "== 3) 自检 =="
python3 - <<'PY'
import shutil
for m in ["pdfplumber", "pdf2image", "pytesseract"]:
    try:
        __import__(m)
        print("OK  ", m)
    except Exception as e:
        print("MISS", m, e)
print("poppler(pdftoppm):", bool(shutil.which("pdftoppm")))
print("tesseract        :", bool(shutil.which("tesseract")))
PY

echo "== done =="
