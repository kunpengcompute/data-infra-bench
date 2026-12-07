#!/usr/bin/env bash
set -euo pipefail
# ============================================================
# 一次性建好「DJ 媒体可跑」的环境(av11:有 VideoCodecContext.close + av.open),Python 版本与 $SRC 相同。
#
# 结构(为什么这次按构造必然成,而不是再赌一次):
#  死结真因 = DJ1.5.2 要 av<12 的 .close();av11 的 conda-forge 包绑 ffmpeg6 整套。
#  ✗ 在【克隆 xarch】里降 av 必然失败:xarch 是 2026 全新栈(ffmpeg8/icu78/zlib1.3.2/aom3.14…),
#    ffmpeg6 要旧 icu/zlib/aom/svt-av1/tesseract,conda 解不开级联降级(最后卡在 zlib1.3.2 ⊥ ffmpeg4)。
#  ✓ 正解 = 【全新】env 让 conda 从零解 av11+ffmpeg6 整图(conda-forge 保证 av11 依赖可共存,必然可解);
#    Python 层从已可用的 $SRC **freeze 原样复制**,版本完全一致不猜——Python 版本取自 $SRC(主线 3.11.18),
#    $SRC 能从 aliyun 装上的 wheel,这里照样装得上。
#  ✓ 分层不打架:conda 只管系统层(av11/ffmpeg6/tesseract/poppler/libsndfile),pip 只管 Python 层。
#
# 用法(两机各一次;可大修、不保留旧的半成品 env):
#   FORCE_RECREATE=1 bash scripts/env/setup_dj_av11_env.sh               # 默认 SRC=xarch DST=xdj
#   SRC=xarch311 DST=xdj FORCE_RECREATE=1 bash scripts/env/setup_dj_av11_env.sh   # 主线环境名为 xarch311 的机器
#   TORCH_FIND_LINKS=<含 torch-2.12.0+cpu wheel 的目录> ...                     # torch 源下载慢时
# $SRC 须为主线 3.11 栈(deploy/benchmark_env_pins.yml 的 xarch);旧 3.10 环境作来源会被拒绝。
# 不动 $SRC(xarch 仍是 daft 基线);DST 才是 DJ-native 的归宿。验通后 run_dual_env 的 DJ_PY 指 DST。
# ============================================================
SRC="${SRC:-xarch}"        # 取 Python 栈版本的来源(已可用的 DJ/daft env)
DST="${DST:-xdj}"          # 新建的 DJ-av11 env
# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi

# 非交互 bash 不自动加载 conda hook;用 CONDA_EXE 反推 base 显式 source。
CONDA_BASE="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || true)}")")"
[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ] || { echo "找不到 conda hook;先 conda activate 任一 env 再跑"; exit 1; }
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

FREEZE="/tmp/${SRC}_pip_freeze.txt"
echo "== 0) 从 $SRC 导出 pip 栈(去掉 av;只保留 name==ver 行,滤掉 @file://、-e、URL) =="
conda env list | awk '{print $1}' | grep -qx "$SRC" || { echo "源 env $SRC 不存在"; exit 1; }
conda run -n "$SRC" python -m pip freeze \
  | grep -E '^[A-Za-z0-9._-]+==[0-9]' \
  | grep -viE '^(av|PyAV)==' > "$FREEZE"
echo "   -> $(wc -l < "$FREEZE") 个包将原样复制(daft/ray/lance/DJ 等版本与 $SRC 一致)"
# Python 版本跟 $SRC 走:freeze 里的 wheel 按 $SRC 的 Python 版本选定,版本不同 --no-deps 照抄会装不上或装错。
PY_VER="$(conda run -n "$SRC" python -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
WANT_PY="${WANT_PY:-3.11}"
[[ "$PY_VER" == "$WANT_PY" || "$PY_VER" == "$WANT_PY".* ]] || { echo "源 env $SRC 是 Python $PY_VER,主线要求 $WANT_PY(deploy/benchmark_env_pins.yml);换 SRC"; exit 1; }
echo "   -> Python $PY_VER(取自 $SRC)"

echo "== 1) 全新 conda 基座 $DST:py$PY_VER + av11(conda-forge 一致解出 ffmpeg6 全套) =="
if conda env list | awk '{print $1}' | grep -qx "$DST"; then
  [[ "${FORCE_RECREATE:-0}" == "1" ]] || { echo "env $DST 已存在;要重建请 FORCE_RECREATE=1"; exit 2; }
  [[ "${CONDA_DEFAULT_ENV:-}" == "$DST" ]] && { echo "你正激活在 $DST;先 conda deactivate 再 FORCE_RECREATE=1"; exit 2; }
  conda env remove -n "$DST" -y
fi
# 关键:create 只钉 python + av。av11 的依赖闭包(ffmpeg6 + aom/svt-av1/codecs)由 conda-forge
# 保证可共存(它就是 av11 的 build 依赖)→ 必然可解。
# ✗ 绝不能再列裸 ffmpeg/tesseract/poppler/libsndfile —— 裸 spec 会被 solver 解成 2026 最新版
#   (ffmpeg8 / tesseract5.5.2 / poppler→icu78),重新撞回 av11 的 ffmpeg6 冲突(上一版就栽在这)。
# pip 显式列出:conda-forge 的 python 3.11 包不再自带 pip,缺了它后面的 pip 会落到 PATH 上别的环境(或系统 pip)。
conda create -n "$DST" -c conda-forge -y "python=$PY_VER" pip 'av=11.0.0'
conda activate "$DST"
# 下面一律用本环境的 python -m pip;先确认 python 确实是 $DST 的,防止装进 PATH 上的 venv 或系统 Python。
[[ "$(command -v python)" == "$CONDA_PREFIX/bin/python" && "$CONDA_PREFIX" == */envs/"$DST" ]] \
  || { echo "python 不是 $DST 的($(command -v python));先 deactivate 其他 venv 再跑"; exit 1; }
python -m pip --version
python -c "import av; from av.video.codeccontext import VideoCodecContext as C; assert hasattr(av,'open') and hasattr(C,'close'), 'av11 不完整'; print('conda av', av.__version__, 'open+close OK')"
# 编译 libsamplerate 用的工具链(纯 build 工具,无 media 依赖→零冲突)。
# libsndfile 不走 conda:pip 的 soundfile wheel 自带它(免再拉 conda media 依赖撞 ffmpeg6)。
# tesseract/poppler 是 PDF-OCR(daft-only),DJ 媒体不需要 → 不装,免得又拉 icu78。
conda install -n "$DST" -c conda-forge -y c-compiler make pkg-config

echo "== 2) libsamplerate(DJ audio 的 samplerate 要;视频/图像不需要 → 失败只告警,不致命) =="
build_lsr() {
  python -c "import ctypes.util,sys; sys.exit(0 if ctypes.util.find_library('samplerate') else 1)" 2>/dev/null && { echo "libsamplerate 已在"; return 0; }
  curl -fkL -o /tmp/lsr.tar.xz https://github.com/libsndfile/libsamplerate/releases/download/0.2.2/libsamplerate-0.2.2.tar.xz || return 1
  ( cd /tmp && rm -rf libsamplerate-0.2.2 && tar xf lsr.tar.xz && cd libsamplerate-0.2.2 \
    && ./configure --prefix="$CONDA_PREFIX" && make -j && make install ) || return 1
  python -c "import ctypes.util,sys; sys.exit(0 if ctypes.util.find_library('samplerate') else 1)" 2>/dev/null
}
if build_lsr; then echo "libsamplerate OK"; else echo "WARN: libsamplerate 没装上 → DJ 音频 samplerate 受影响;视频/图像不受影响,继续"; fi

echo "== 3) pip 原样复制 $SRC 的 Python 栈(daft0.7.2/ray/lance/DJ1.5.2/…) =="
# --no-deps:freeze 本身就是完整闭包(178 个=全部),逐个按钉版装、不再让 pip 重解依赖。
# 否则 pip 新解析器会对全表元数据求交,撞上 $SRC 实际能共存、但元数据过度声明的约束
# (如 opencv-python4.13 元数据写 numpy>=2,而 $SRC 跑的是 conda numpy1.26.4,运行期没事)。
# torch 是 CPU 版(2.12.0+cpu),只在 pytorch CPU 源上有,与 rebuild_xarch.sh 同源。
# 该源下载慢或断流时,先把 wheel 下到本地目录,设 TORCH_FIND_LINKS=<目录> 代替默认源。
TORCH_FIND_LINKS="${TORCH_FIND_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/cpu/}"
python -m pip install "${PIP_ARGS[@]}" -f "$TORCH_FIND_LINKS" --no-deps -r "$FREEZE"

# --no-deps + freeze 的代价:freeze 是从 $SRC(xarch) 导出的,$SRC 里没有的包 xdj 也不会有。
# 这会让 xdj 同时缺 PyYAML 和 py-data-juicer —— 而 deploy/benchmark_env_pins.yml 明确钉了
# xdj 必须有 py-data-juicer 1.5.2。缺 DJ 时 runner 会回退到源码树(版本未知),两机跑的就不是
# 同一份实现,document_minhash_deduplicator 这类 divergent 算子的跨架构对比直接失效。
# 故这里**按 pin 文件显式补齐**,不依赖 $SRC 恰好装了它们(已装则 pip 秒过)。
python -m pip install "${PIP_ARGS[@]}" pyyaml
python -m pip install "${PIP_ARGS[@]}" --no-deps "py-data-juicer==1.5.2"
# DJ 1.5.2 的 clean_html_mapper 用 selectolax.parser,selectolax 1.0 已删除该模块(装了 1.x 时文本链 0 行);
# pyproject 要求凡装 DJ 处都钉 0.4.10。$SRC 里是什么版本都以此为准。
python -m pip install "${PIP_ARGS[@]}" --no-deps "selectolax==0.4.10"
# torch 为 CPU 版时 torchcodec 也须换成 CPU 版:PyPI 的 torchcodec 按 CUDA 版 torch 编译(链接 libnvrtc/
# libtorch_cuda),在 CPU 版 torch 下加载失败,DJ audio_nmf_snr_filter 直接报错。CPU 版与 torch 同源。
TORCH_VER="$(python -c 'import importlib.metadata as m; print(m.version("torch"))')"
TC_VER="$(python -c 'import importlib.metadata as m; print(m.version("torchcodec"))' 2>/dev/null || true)"
if [[ "$TORCH_VER" == *+cpu && -n "$TC_VER" && "$TC_VER" != *+cpu ]]; then
  python -m pip install "${PIP_ARGS[@]}" -f "$TORCH_FIND_LINKS" --no-deps "torchcodec==${TC_VER}+cpu"
fi

echo "== 3.5) 放宽 DJ audio_nmf_snr_filter 的 torchcodec==0.7 钉(ARM 无该 wheel;用环境配套的 0.14) =="
python "$(dirname "$0")/patch_dj_audio_torchcodec.py" || echo "WARN: torchcodec 钉补丁未应用(DJ 结构可能变了),音频 nmf_snr 可能受影响"

echo "== 4) 自检 =="
# 运行入口(run_perf_rounds 等)把环境 lib 放在 LD_LIBRARY_PATH 最前,自检同样设置(torchcodec 要找 FFmpeg 6 的 libav*)
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python - <<'PY'
import sys, data_juicer, daft, ray, lance, pyarrow, numpy, av, cv2, librosa, torch, torchcodec
from torchcodec.decoders import AudioDecoder  # DJ audio_nmf_snr_filter 依赖;CPU 版 torch 须配 CPU 版 torchcodec
import yaml  # runner/dj_native.py 直接依赖;--no-deps 装法下最容易缺的就是它
import selectolax.parser  # DJ clean_html_mapper 依赖;selectolax 1.x 无此模块
from av.video.codeccontext import VideoCodecContext as C
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchcodec", torchcodec.__version__)
print("DJ", data_juicer.__version__, "| daft", daft.__version__, "| ray", ray.__version__,
      "| lance", lance.__version__, "| pa", pyarrow.__version__, "| np", numpy.__version__)
print("av", av.__version__, "| open", hasattr(av, "open"), "| close", hasattr(C, "close"), "| cv2", cv2.__version__)
assert hasattr(av, "open") and hasattr(C, "close"), "av 不满足 DJ 媒体(应 av11/open+close)"
PY
echo ""
echo "OK:DJ-av11 env = $DST(py$PY_VER / av11 / DJ1.5.2 / 其余版本与 $SRC 一致)"
echo "验:export VOLC_DE_BENCH_ROOT=$VOLC_DE_BENCH_ROOT; conda activate $DST"
echo "   python runner/run_perf_suite.py --task tasks/video_clip_etl.json --engine datajuicer_native --out_dir /tmp/djv --cluster_profile '{\"dj_np\":4}' 2>&1 | tail -6   # 应 out>0"
