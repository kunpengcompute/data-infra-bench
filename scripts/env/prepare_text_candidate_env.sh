#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "usage: BASE_PYTHON=<existing Python 3.11 with DJ 1.5.2> bash $0 <new isolated environment>" >&2
  exit 2
fi
BASE_PYTHON=${BASE_PYTHON:-python3}
INDEX=${CANDIDATE_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
if [[ "$INDEX" != https://* ]]; then
  echo "candidate package source must use HTTPS; certificate bypass is not supported" >&2
  exit 2
fi
DEST=$(realpath -m "$1")
if [[ -e "$DEST" || -L "$DEST" ]]; then
  echo "refusing to overwrite an existing candidate environment: $DEST" >&2
  exit 2
fi
"$BASE_PYTHON" -c 'import sys, importlib.metadata as m; assert sys.version_info[:2] == (3, 11); assert m.version("py-data-juicer") == "1.5.2"'
"$BASE_PYTHON" -m venv --system-site-packages "$DEST"
"$DEST/bin/python" -m pip install --only-binary=:all: --no-deps --index-url "$INDEX" \
  selectolax==0.4.10 ftfy==6.3.1 wcwidth==0.9.4
"$DEST/bin/python" -c 'import selectolax.parser, ftfy, wcwidth, importlib.metadata as m, json, sys; print(json.dumps({"python": sys.executable, "versions": {p: m.version(p) for p in ("selectolax", "ftfy", "wcwidth", "py-data-juicer")}}))'
