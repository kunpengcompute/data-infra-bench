#!/usr/bin/env bash
# 从源码构建向量检索使用的 Lance 版本（默认配置为 V0，其他版本通过 VECTOR_BUILD_CONFIG 提供），装进独立 venv。
#
# 用法：
#   bash scripts/env/build_lance_variant.sh <LABEL> <VENV_DIR> [--dry-run | --info-only]
#   --info-only：不重新检出与编译，只按已有源码目录与 wheel 重新生成 BUILD_INFO.json（要求已安装的原生库
#                与 wheel 内的一致，否则失败）
# 环境变量：
#   SRC_ROOT        源码检出目录（默认 $HOME/lance_variants）
#   BASE_PYTHON     建 venv 用的 Python（默认 python3；须与其余版本一致）
#   LANCE_RUSTFLAGS 三个版本共用的 RUSTFLAGS（默认空 = 通用构建）；同一台机器上各版本必须相同
#   PIP_ARGS        pip 额外参数（benchmark主机证书配置须带镜像，如
#                   "-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com"）
#
# 产物：<VENV_DIR>/BUILD_INFO.json，记录 commit、工具链、RUSTFLAGS、wheel sha256，以及 aarch64 上
# SVE 距离表是否真的编译进去（build.rs 在编译器不支持时只打印 warning，构建照常成功）。
# 编排器 run 开跑前读取该文件，commit 不符或 V2 未编进 SVE 时报错。
set -euo pipefail

LABEL=${1:?用法: build_lance_variant.sh <LABEL> <VENV_DIR> [--dry-run]}
VENV=${2:?用法: build_lance_variant.sh <LABEL> <VENV_DIR> [--dry-run]}
DRY=${3:-}
REPO_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC_ROOT=${SRC_ROOT:-$HOME/lance_variants}
BASE_PYTHON=${BASE_PYTHON:-python3}
LANCE_RUSTFLAGS=${LANCE_RUSTFLAGS:-}
read -r -a PIP_EXTRA <<< "${PIP_ARGS:-}"

# 派生版本（如 V2 = V1 的提交 + cherry-pick SVE 提交）：base_build 给出基线版本，cherry_pick 依次应用
read -r URL COMMIT PICKS < <("$BASE_PYTHON" - "${VECTOR_BUILD_CONFIG:-$REPO_ROOT/configs/lance_vector_search.json}" "$LABEL" <<'PY'
import json, sys
builds = json.load(open(sys.argv[1]))["builds"]
b = builds.get(sys.argv[2])
if b is None:
    sys.exit(f"configs/lance_vector_search.json 中没有版本 {sys.argv[2]}")
commit = builds[b["base_build"]]["commit"] if b.get("base_build") else b["commit"]
print(b["repo"], commit, ",".join(b.get("cherry_pick") or []) or "-")
PY
)
[[ "$PICKS" == "-" ]] && PICKS=""
SRC="$SRC_ROOT/$LABEL-${COMMIT:0:12}${PICKS:+-p${PICKS:0:8}}"

run() {  # 打印并执行；--dry-run 只打印
  printf '+'; printf ' %q' "$@"; printf '\n'
  [[ "$DRY" == "--dry-run" ]] || "$@"
}

echo "[build] $LABEL repo=$URL commit=$COMMIT src=$SRC venv=$VENV RUSTFLAGS='${LANCE_RUSTFLAGS}'"
if [[ "$DRY" == "--info-only" ]]; then
  HEAD=$(git -C "$SRC" rev-parse HEAD)
  [[ -z "$PICKS" && "$HEAD" != "$COMMIT" ]] && { echo "[build] $SRC 的 HEAD $HEAD 与配置 $COMMIT 不符" >&2; exit 1; }
  git -C "$SRC" merge-base --is-ancestor "$COMMIT" HEAD || { echo "[build] $SRC 不含基线提交 $COMMIT" >&2; exit 1; }
  LOG="$VENV/build.log"
fi
for tool in git cargo rustc protoc cc; do
  command -v "$tool" >/dev/null || { echo "[build] 缺少 $tool" >&2; [[ "$DRY" == "--dry-run" ]] || exit 1; }
done

if [[ "$DRY" != "--info-only" ]]; then
if [[ ! -d "$SRC/.git" ]]; then
  run git clone --filter=blob:none "$URL" "$SRC"
fi
run git -C "$SRC" fetch --depth 1 origin "$COMMIT"
run git -C "$SRC" checkout --detach "$COMMIT"
if [[ "$DRY" != "--dry-run" ]]; then
  HEAD=$(git -C "$SRC" rev-parse HEAD)
  [[ "$HEAD" == "$COMMIT" ]] || { echo "[build] 检出的 HEAD $HEAD 与配置 $COMMIT 不符" >&2; exit 1; }
fi
IFS=',' read -r -a PICK_LIST <<< "$PICKS"
for p in "${PICK_LIST[@]}"; do
  [[ -n "$p" ]] || continue
  run git -C "$SRC" fetch --depth 2 origin "$p"
  # 冲突时直接失败：派生版本必须是"基线 + 被测补丁"，不得手工解冲突
  run git -C "$SRC" -c user.name=vecbench -c user.email=vecbench@localhost cherry-pick "$p"
done

run "$BASE_PYTHON" -m venv "$VENV"
run "$VENV/bin/pip" install "${PIP_EXTRA[@]}" "maturin>=1.5,<2" numpy pyarrow
LOG="$VENV/build.log"
if [[ "$DRY" == "--dry-run" ]]; then
  echo "+ (cd $SRC/python && RUSTFLAGS='${LANCE_RUSTFLAGS}' $VENV/bin/maturin build --release --out $SRC/dist-$LABEL) > $LOG 2>&1"
else
  (cd "$SRC/python" && RUSTFLAGS="$LANCE_RUSTFLAGS" "$VENV/bin/maturin" build --release --out "$SRC/dist-$LABEL") \
    > "$LOG" 2>&1 || { echo "[build] maturin 失败，见 $LOG" >&2; exit 1; }
fi
WHEEL=$(ls -t "$SRC/dist-$LABEL"/pylance-*.whl 2>/dev/null | head -1 || true)
[[ -n "$WHEEL" || "$DRY" == "--dry-run" ]] || { echo "[build] 找不到 wheel" >&2; exit 1; }
run "$VENV/bin/pip" install "${PIP_EXTRA[@]}" --force-reinstall --no-deps "${WHEEL:-<wheel>}"
fi   # 非 --info-only
WHEEL=$(ls -t "$SRC/dist-$LABEL"/pylance-*.whl 2>/dev/null | head -1 || true)

[[ "$DRY" == "--dry-run" ]] && exit 0
SVE=null
if [[ "$(uname -m)" == "aarch64" ]]; then
  if grep -q "Skipping build of SVE dist_table" "$LOG"; then SVE=false
  elif grep -q "sve_dist_table" "$SRC/rust/lance-linalg/build.rs" 2>/dev/null; then SVE=true
  else SVE=not_applicable; fi
fi
"$VENV/bin/python" - "$VENV/BUILD_INFO.json" <<PY
import hashlib, json, subprocess, sys, time
sys.path.insert(0, "$REPO_ROOT")
from runner.vector_bench_run import native_lib_sha256, wheel_native_lib_sha256   # 与运行期核对用同一算法
installed, in_wheel = native_lib_sha256(), wheel_native_lib_sha256("$WHEEL")
if not installed or installed != in_wheel:
    sys.exit(f"[build] 已安装的 Lance 原生库（{installed}）与 wheel 内的（{in_wheel}）不一致")
def out(*a):
    try:   # 在源码目录执行：仓库自带 rust-toolchain 时，rustc / cargo 版本以源码目录为准
        return subprocess.run(list(a), capture_output=True, text=True, cwd="$SRC").stdout.strip().splitlines()[0]
    except Exception as e:
        return f"unavailable: {e}"
info = {"label": "$LABEL", "repo": "$URL", "commit": "$COMMIT", "cherry_picks": [x for x in "$PICKS".split(",") if x],
        "head": out("git", "-C", "$SRC", "rev-parse", "HEAD"), "rustflags": "$LANCE_RUSTFLAGS",
        "rustc": out("rustc", "-V"), "cargo": out("cargo", "-V"), "cc": out("cc", "--version"),
        "protoc": out("protoc", "--version"), "arch": out("uname", "-m"),
        "sve_dist_table_built": None if "$SVE" == "null" else ("$SVE" == "true" if "$SVE" in ("true", "false") else "$SVE"),
        "wheel": "$WHEEL", "wheel_sha256": hashlib.sha256(open("$WHEEL", "rb").read()).hexdigest(),
        "installed_native_lib_sha256": installed, "wheel_native_lib_sha256": in_wheel,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
json.dump(info, open(sys.argv[1], "w"), indent=1)
print(json.dumps(info, ensure_ascii=False))
PY
