#!/usr/bin/env bash
set -euo pipefail

DE_BENCH="${VOLC_DE_BENCH_ROOT:-$HOME/bench_data}"
WHEELS="${DE_BENCH}/wheels"
DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! compgen -G "${WHEELS}/*.whl" >/dev/null; then
  echo "[wheels] missing wheel files in ${WHEELS}" >&2
  exit 2
fi

# The core manifest pins "selectolax<1.0" for the Data-Juicer parser.
python -m pip install --no-index --find-links "${WHEELS}" -r "${DEPLOY_DIR}/requirements-wheels-p0-core.txt"

for package in cython ray; do
  if compgen -G "${WHEELS}/${package}-*.whl" >/dev/null; then
    python -m pip install --no-index --find-links "${WHEELS}" "${package}"
  fi
done

# --- 冒烟 import，确认关键包可加载 ---
echo "[wheels] verify imports..."
python - <<'PY'
mods = ["yaml", "loguru", "jsonargparse", "datasets", "selectolax.parser"]  # DJ clean_html 用 .parser
for m in mods:
    __import__(m)
    print("OK", m)
try:
    import lance_namespace
    print("OK lance_namespace")
except ImportError:
    import lance.namespace  # type: ignore
    print("OK lance.namespace")
PY

echo "[wheels] done"
