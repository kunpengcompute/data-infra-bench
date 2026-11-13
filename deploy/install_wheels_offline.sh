# =============================================================================
# install_wheels_offline.sh — 从 $DE_BENCH/wheels/ 离线安装 pip 依赖
#
# 场景：Linux 服务器无法访问 PyPI，Windows 侧先 download_wheels 再 scp 上传
# 用法：bash deploy/install_wheels_offline.sh
#
# 若无 wheels 目录或为空，脚本 exit 0（skip），不阻断 setup_de_bench.sh
# =============================================================================
#!/usr/bin/env bash
set -euo pipefail

DE_BENCH="${VOLC_DE_BENCH_ROOT:-$HOME/bench_data}"
WHEELS="${DE_BENCH}/wheels"

if [[ ! -d "${WHEELS}" ]]; then
  echo "[wheels] skip: ${WHEELS} not found"
  exit 0
fi

count="$(find "${WHEELS}" -maxdepth 1 -name '*.whl' 2>/dev/null | wc -l)"
if [[ "${count}" -eq 0 ]]; then
  echo "[wheels] skip: no .whl in ${WHEELS}"
  exit 0
fi

echo "[wheels] installing from ${WHEELS} (${count} wheels)..."

# --- 构建工具与 Lance/DJ 公共依赖（单包失败不阻断整体）---
pip install --no-index --find-links "${WHEELS}" \
  maturin setuptools wheel pip \
  lance-namespace lance-namespace-urllib3-client \
  PyYAML loguru jsonargparse datasets "selectolax<1.0" \
  2>&1 | tail -20 || true

if compgen -G "${WHEELS}/cython-*.whl" >/dev/null; then
  pip install --no-index --find-links "${WHEELS}" cython 2>&1 | tail -5 || true
fi

# --- Ray 及其运行时依赖（优先 wheel，避免 bazel 源码编译）---
if compgen -G "${WHEELS}/ray-*.whl" >/dev/null; then
  pip install --no-index --find-links "${WHEELS}" \
    grpcio msgpack protobuf jsonschema filelock 2>&1 | tail -10 || true
  pip install --no-index --find-links "${WHEELS}" ray 2>&1 | tail -10 || true
fi

# --- P0 requirements 清单（见 requirements-wheels-p0.txt）---
REQ="${DE_BENCH}/data-infra-bench/deploy/requirements-wheels-p0.txt"
if [[ -f "${REQ}" ]]; then
  pip install --no-index --find-links "${WHEELS}" -r "${REQ}" || {
    echo "[wheels] WARN: partial install; check missing wheels in ${WHEELS}" >&2
  }
fi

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
