#!/usr/bin/env bash
# ============================================================
# 解析 benchmark 主线 python —— 免手动 conda activate / export PY，实现一键跑脚本。
#
# 输出：可用 python 的绝对路径到 stdout（找不到则非零退出，提示到 stderr）。
# 供 collect_d4_facts.sh 等入口脚本调用：PY="$(bash scripts/env/resolve_py.sh)"。
#
# 解析优先级：
#   1. 显式 $PY（齐全就用）
#   2. 机器本地缓存 .volc_py.local（gitignored；命中直接用，跳过扫描）
#   3. 扫全机 conda env，选 daft/lance/pyarrow 齐全的；**优先版本对齐 pin**
#      (daft 0.7.2 / lance 7.0.0 / pyarrow 22.0.0)，无对齐则取任一齐全的
#   命中后写缓存，下次秒中。
#
# 版本口径来自 deploy/benchmark_env_pins.yml（x86 实跑、11/11 golden 通过的版本）。
# ============================================================
set -uo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="${VOLC_PY_CACHE:-$REPO/.volc_py.local}"
WANT_DAFT="${VOLC_WANT_DAFT:-0.7.2}"
WANT_LANCE="${VOLC_WANT_LANCE:-7.0.0}"
WANT_PA="${VOLC_WANT_PA:-22.0.0}"
WANT_AV="${VOLC_WANT_AV:-17.1.0}"   # av 区分 daft 主线(xarch=17) vs DJ 基线(xdj=11)——不能拿 xdj 跑主线
WANT_NUMPY="${VOLC_WANT_NUMPY:-1.26.4}"  # numpy 必须 1.26.4：>=2 会让 Daft 0.7.2 的 copy=False 崩

_have_deps() { [[ -n "${1:-}" && -x "$1" ]] && "$1" -c 'import daft,lance,pyarrow' >/dev/null 2>&1; }

# 完整对齐 = daft/lance/pyarrow **且 av** 都等于 pin。加 av 是为了**排除 DJ 基线 xdj(av11)**：
# 它 daft/lance/pyarrow 与 xarch 相同但 av=11，拿来跑 daft 主线媒体链会出错。
_aligned() {
  "$1" - "$WANT_DAFT" "$WANT_LANCE" "$WANT_PA" "$WANT_AV" "$WANT_NUMPY" <<'PY' >/dev/null 2>&1
import sys, daft, lance, pyarrow, numpy
wd, wl, wp, wa, wn = sys.argv[1:6]
try:
    import av; av_v = str(av.__version__)
except Exception:
    av_v = None
ok = (str(daft.__version__) == wd and str(lance.__version__) == wl
      and str(pyarrow.__version__) == wp and av_v == wa
      and str(numpy.__version__) == wn)
sys.exit(0 if ok else 1)
PY
}

# 1) 显式 PY
if [[ -n "${PY:-}" ]] && _have_deps "$PY"; then echo "$PY"; exit 0; fi

# 2) 缓存
if [[ -f "$CACHE" ]]; then
  cached="$(head -1 "$CACHE" 2>/dev/null || true)"
  if _have_deps "$cached"; then echo "$cached"; exit 0; fi
  echo "[resolve_py] 缓存失效（$cached 已不可用），重新扫描" >&2
fi

# 3) 扫全机 conda env
declare -a cands=()
[[ -n "${CONDA_PREFIX:-}" ]] && cands+=("$CONDA_PREFIX/bin/python")
while IFS= read -r p; do [[ -n "$p" ]] && cands+=("$p"); done < <(
  ls -d /*/anaconda3/envs/*/bin/python \
        /*/miniconda3/envs/*/bin/python \
        /root/miniconda3/envs/*/bin/python \
        /opt/*/envs/*/bin/python 2>/dev/null | sort -u)
cands+=("$(command -v python 2>/dev/null || true)" "$(command -v python3 2>/dev/null || true)")

# 只认**完整对齐 x86 的 xarch**；同为对齐时优先名字带 /xarch/ 的（正牌主线）。
# anyok = 齐全但未完整对齐（多半是 xdj 的 av11，或其它版本）——默认**不**用，除非显式放行。
best=""; best_xarch=""; anyok=""
for p in "${cands[@]}"; do
  _have_deps "$p" || continue
  [[ -z "$anyok" ]] && anyok="$p"
  if _aligned "$p"; then
    [[ -z "$best" ]] && best="$p"
    if [[ "$p" == */xarch/* && -z "$best_xarch" ]]; then best_xarch="$p"; fi
  fi
done
chosen="${best_xarch:-$best}"

if [[ -n "$chosen" ]]; then
  printf '%s\n' "$chosen" > "$CACHE" 2>/dev/null || true
  echo "[resolve_py] 选中(完整对齐 x86：daft/lance/pyarrow/av)：$chosen → 已缓存 $CACHE" >&2
  echo "$chosen"; exit 0
fi

# 有齐全但未对齐的环境（如 DJ 基线 xdj av11）：默认拒用，避免拿错线跑主线。
if [[ -n "$anyok" ]]; then
  echo "[resolve_py][FATAL] 只找到 daft/lance/pyarrow 齐全但**未完整对齐** x86 的环境（如 $anyok，" >&2
  echo "[resolve_py][FATAL] 多半是 DJ 基线 xdj av11，非 daft 主线 xarch av17）。不自动使用以免踩坑。" >&2
  echo "[resolve_py][FATAL] 正解：建正牌 xarch → bash scripts/env/rebuild_xarch.sh" >&2
  echo "[resolve_py][FATAL] 明知要用可 export VOLC_PY_ALLOW_UNALIGNED=1 放行（不推荐，perf 不公平）。" >&2
  if [[ "${VOLC_PY_ALLOW_UNALIGNED:-0}" == "1" ]]; then
    printf '%s\n' "$anyok" > "$CACHE" 2>/dev/null || true
    echo "[resolve_py][WARN] VOLC_PY_ALLOW_UNALIGNED=1 → 放行未对齐环境：$anyok" >&2
    echo "$anyok"; exit 0
  fi
  exit 2
fi

echo "[resolve_py][FATAL] 全机找不到 daft/lance/pyarrow 齐全的 python。" >&2
echo "[resolve_py][FATAL] 建环境：bash scripts/env/rebuild_xarch.sh" >&2
exit 2
