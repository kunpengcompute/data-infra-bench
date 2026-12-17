#!/usr/bin/env bash
# ============================================================
# AD hardcase oracle 专用环境：.venv_nusc_oracle（--system-site-packages 继承 xarch 的 lance/pyarrow/numpy）
# + nuScenes devkit。devkit 声明的依赖（opencv/shapely/pycocotools…）会拖动 numpy 等主线 pin，
# 故 --no-deps 只装 oracle 实际需要的：nuscenes-devkit / pyquaternion / matplotlib，
# 以及 map-expansion API（NuScenesMap，判自车∈路口）要的 shapely / descartes（cv2 继承自 xarch）。
# 不动 xarch 主线 env。
#
# 用法：bash scripts/env/setup_nusc_oracle_venv.sh            # PY 缺省走 resolve_py.sh（xarch）
# 自检：.venv_nusc_oracle/bin/python -c "from nuscenes.nuscenes import NuScenes"
# ============================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$(bash "$REPO/scripts/env/resolve_py.sh")}"
VENV="${VENV:-$REPO/.venv_nusc_oracle}"
# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi

[[ -x "$VENV/bin/python" ]] || "$PY" -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q "${PIP_ARGS[@]}" --no-deps "nuscenes-devkit==1.2.0" "pyquaternion==0.9.9" \
    "shapely>=2.0,<2.1" "descartes==1.1.0"   # 范围而非精确版本：已装即满足，离线主机可重跑
"$VENV/bin/pip" install -q "${PIP_ARGS[@]}" "matplotlib<3.10" "numpy==1.26.4"
"$VENV/bin/python" -c "from nuscenes.nuscenes import NuScenes; from nuscenes.map_expansion.map_api import NuScenesMap; import numpy; print('[nusc-oracle] devkit + map API OK, numpy', numpy.__version__)"
