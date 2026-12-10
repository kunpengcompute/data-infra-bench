#!/usr/bin/env bash
# ============================================================
# 重建 benchmark 主线环境 `xarch`（ARM/x86 共用同一套；名字历史遗留，非 x86 专用）。
#
# 权威版本 = deploy/benchmark_env_pins.yml。sentence-transformers 须 <5、transformers 须 >=4.41,<4.50：
# 更高版本会触发 vectorize 的 meta-tensor 错误与 torchcodec 崩溃。
#
# 目标版本（自检会断言核心三个）：
#   python 3.11.18 · daft 0.7.2 · pylance(lance) 8.0.1 · pyarrow 22.0.0 · ray 2.48.0 · av 17.1.0
#
# 用法（先激活 conda base）:
#   bash scripts/env/rebuild_xarch.sh                 # 建 xarch（已存在则报错，用 FORCE_RECREATE=1 覆盖）
#   FORCE_RECREATE=1 bash scripts/env/rebuild_xarch.sh
#   ENV_NAME=xarch2 bash scripts/env/rebuild_xarch.sh # 换名（先建新的验通再切，不动现有 xarch）
#
# pip 索引：默认阿里云 PyPI 镜像；设置 PIP_ARGS 覆盖（PIP_ARGS= 为空时使用 pip 默认索引）。
# torch / torchcodec 的 CPU 版取自 TORCH_FIND_LINKS（默认阿里云 pytorch CPU 源）；该源常断流时，
# 先把 torch-2.12.0+cpu 与 torchcodec-0.14.0+cpu 的 wheel 下到本地目录，再设 TORCH_FIND_LINKS=<目录>。
# ============================================================
set -uo pipefail

ENV_NAME="${ENV_NAME:-xarch}"
PY_VER="${PY_VER:-3.11.18}"
TORCH_FIND_LINKS="${TORCH_FIND_LINKS:-https://mirrors.aliyun.com/pytorch-wheels/cpu/}"
if [[ -v PIP_ARGS ]]; then read -r -a PIP_ARGS <<< "$PIP_ARGS"; else PIP_ARGS=(-i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com); fi

echo "[rebuild-xarch] env=$ENV_NAME python=$PY_VER arch=$(uname -m)"

# ---- conda 定位 ----
CONDA_BASE="$(conda info --base 2>/dev/null || true)"
if [[ -z "$CONDA_BASE" ]]; then
  echo "[rebuild-xarch][FATAL] 找不到 conda（先 source <miniconda>/etc/profile.d/conda.sh 或激活 base）。" >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

# ---- CA 证书兜底 ----
# 常见坑：激活某 env 时 conda 把 SSL_CERT_FILE/REQUESTS_CA_BUNDLE/CURL_CA_BUNDLE 指向该 env 内
# 的 certifi。删/换 env 后该路径失效 → conda/pip 的 HTTPS 全崩（"Could not find TLS CA bundle"）。
# 指到 base 的 certifi（存在则用），否则 unset 让 requests 用自带默认。
_BASE_CERT="$(ls "$CONDA_BASE"/lib/python*/site-packages/certifi/cacert.pem 2>/dev/null | head -1)"
if [[ -n "$_BASE_CERT" ]]; then
  export SSL_CERT_FILE="$_BASE_CERT" REQUESTS_CA_BUNDLE="$_BASE_CERT" CURL_CA_BUNDLE="$_BASE_CERT"
  echo "[rebuild-xarch] CA 证书 → $_BASE_CERT"
else
  unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE 2>/dev/null || true
  echo "[rebuild-xarch] 未找到 base certifi，已 unset CA env（用 requests 默认）"
fi

# 若当前就活在目标 env 里，conda 不让删「当前环境」→ 先切回 base（可能叠了多层，逐层退）。
while [[ "${CONDA_DEFAULT_ENV:-}" == "$ENV_NAME" ]]; do
  echo "[rebuild-xarch] 当前活在 $ENV_NAME，先 conda deactivate 才能删它"
  conda deactivate || break
done

# ---- 已存在处理 ----
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  if [[ "${FORCE_RECREATE:-0}" == "1" ]]; then
    echo "[rebuild-xarch] 已存在 $ENV_NAME，FORCE_RECREATE=1 → 删除重建"
    conda env remove -n "$ENV_NAME" -y
  else
    echo "[rebuild-xarch][FATAL] env '$ENV_NAME' 已存在。确认要覆盖就 FORCE_RECREATE=1 重跑，" >&2
    echo "[rebuild-xarch][FATAL] 或 ENV_NAME=xarch2 建到新名字先验证。" >&2
    exit 2
  fi
fi

# ---- 建 env（numpy 走 conda，与 x86 同源：x86 freeze 显示 numpy@conda-feedstock 1.26.4）----
# 关键：x86 的 numpy 由 conda 装在 pip 之前，故 opencv-python 4.13.0.92(元数据要 numpy>=2)能与
# numpy 1.26.4 共存(运行时兼容，x86 已证)；ARM 上若让 pip 一起解会假冲突。先 conda 钉 numpy。
echo "[rebuild-xarch] conda create -n $ENV_NAME python=$PY_VER numpy=1.26.4 ..."
# ⚠️ conda create 可能因镜像抖动(IncompleteRead)半路失败但 exit!=0；**必须拦住**，否则后续
# conda activate 静默失败(EnvironmentNameNotFound) → pip 落到 base env(可能是别的 python 版本)
# → numpy 无对应 wheel 转源码编译 → 缺 gcc 崩，且污染 base。
if ! conda create -n "$ENV_NAME" -c conda-forge -y "python=$PY_VER" "numpy=1.26.4" pip; then
  echo "[rebuild-xarch][FATAL] conda create 失败(多半镜像抖动 IncompleteRead)。重跑本脚本即可(pkgs 已缓存)。" >&2
  exit 3
fi
conda activate "$ENV_NAME"
# 二次确认真激活到目标 env(防 activate 静默失败后 pip 污染 base)
_ACT_PREFIX="$(python -c 'import sys;print(sys.prefix)' 2>/dev/null)"
if [[ "$_ACT_PREFIX" != *"/envs/$ENV_NAME" ]]; then
  echo "[rebuild-xarch][FATAL] 未激活到 $ENV_NAME(当前 sys.prefix=$_ACT_PREFIX)。中止,拒绝往 base 装。" >&2
  exit 3
fi
echo "[rebuild-xarch] 已激活 $ENV_NAME → $_ACT_PREFIX  ($(python --version 2>&1))"
python -m pip install --upgrade pip setuptools wheel "${PIP_ARGS[@]}"

# numpy 硬钉：任何后续 install（含 best-effort torch/torchvision/transformers/st/imagededup）
# 都不得把 numpy 顶过 1.26.4。Daft 0.7.2 在 arrow↔numpy 边界用 np.array(copy=False)，numpy>=2
# 语义变更(copy=False=禁止拷贝)→ vectorize/minhash UDF 转 numpy 时 DaftError::PyO3Error 崩。
# torch/st 那批 pip 可能把 conda 的 numpy 1.26.4 顶到 2.x，导致上述崩溃。
_CONSTRAINTS="$(mktemp)"; echo "numpy==1.26.4" > "$_CONSTRAINTS"
PIP_ARGS+=(-c "$_CONSTRAINTS")
echo "[rebuild-xarch] numpy 已钉死 1.26.4（pip constraints，防被 torch/st 顶到 2.x）"

# ---- 核心栈（必须成功；失败即停）版本逐一对齐 x86 pip freeze ----
# 不含 numpy(conda 已装)、不含 opencv(单独 --no-deps 装，避 numpy>=2 假冲突)。
# 补齐 x86 有而早前漏的：imagededup(image_deduplicator)、scenedetect(video 场景)、soundfile、py-spy。
echo "[rebuild-xarch] 安装核心栈（daft/ray/lance/pyarrow/DJ 适配/媒体/pdf）..."
set -e
python -m pip install "${PIP_ARGS[@]}" \
  daft==0.7.2 \
  ray==2.48.0 \
  pylance==8.0.1 \
  lance-namespace==0.8.6 \
  pyarrow==22.0.0 \
  pandas==2.3.3 \
  psutil==7.2.2 \
  pyyaml==6.0.3 \
  py-data-juicer==1.5.2 \
  pytest==9.1.1 \
  py-spy==0.4.2 \
  av==17.1.0 \
  rosbags==0.11.9 \
  soundfile==0.14.0 \
  datasets==5.0.0 \
  fasttext-wheel==0.9.2 \
  kenlm==0.3.0 \
  sentencepiece==0.2.1 \
  librosa==0.11.0 \
  resampy==0.4.3 \
  samplerate==0.1.0 \
  soxr==1.1.0 \
  pdfplumber==0.11.10 \
  pdf2image==1.17.0 \
  pytesseract==0.3.13 \
  reportlab==5.0.0
# opencv 单独 --no-deps：它 wheel 元数据要 numpy>=2，但运行时与 numpy 1.26.4 兼容(x86 已证)；
# --no-deps 让 pip 不因此升级/冲突(opencv 唯一依赖 numpy，已由 conda 满足)。
python -m pip install "${PIP_ARGS[@]}" --no-deps opencv-python==4.13.0.92
set +e

# imagededup/scenedetect 不装：代码未使用；它们会拉入不匹配的 torchvision，并把 opencv 降到 4.11。

# ---- 向量化栈 ----
# 版本按 x86 freeze 真实值：transformers 4.49.0 / sentence-transformers 4.1.0 / torchcodec 0.14.0+cpu
# （torchcodec 0.14.0 与当前 xarch/xdj 及 requirements 统一；st 非 5.x）。
# torchcodec 必须用 CPU 版：PyPI 的 torchcodec 按 CUDA 版 torch 编译（链接 libnvrtc/libtorch_cuda），
# 与 torch+cpu 同装时 `import torchcodec.decoders` 报 "Could not load libtorchcodec"。
#
# ⚠️ 拆成两段装：把 torchcodec 和 torch/transformers/st 合成一条
# pip 时，aarch64 上 torchcodec 常解不动/装失败 → 整条 `||` 走 WARN 分支，连带 transformers/
# sentence-transformers 一起没装上 → env 假"✅对齐"、vectorize 一跑就 ModuleNotFoundError。
# 故：① 文本 vectorize 必需的 torch/transformers/st/safetensors **单独一段**，装完
# 后自检**必检**（缺了整个 env 判失败）；② torchcodec（仅 video 解码用，aarch64 易失败）另起一段
# best-effort，失败不牵连文本向量化。
echo "[rebuild-xarch] 安装文本向量化栈（torch/transformers/st，vectorize 必需）..."
# 用 CPU 版 torch：GPU 环节均为占位，默认 wheel 在 ARM/x86 都会带约 2.9 GB 的 NVIDIA 库。
python -m pip install "${PIP_ARGS[@]}" -f "$TORCH_FIND_LINKS" \
  "torch==2.12.0+cpu" \
  transformers==4.49.0 \
  sentence-transformers==4.1.0 \
  safetensors==0.8.0 \
  || echo "[rebuild-xarch][WARN] 文本向量化栈安装失败——vectorize 会 fail；自检会红着脸报错(非静默)。"

echo "[rebuild-xarch] 安装 torchcodec（仅 video 解码用，aarch64 易失败，best-effort）..."
python -m pip install "${PIP_ARGS[@]}" -f "$TORCH_FIND_LINKS" --no-deps "torchcodec==0.14.0+cpu" \
  || echo "[rebuild-xarch][WARN] torchcodec 装失败——video 解码路径受影响，文本 vectorize 不受影响。"

# ---- 系统工具（跟 PyAV 分开装，避免 solver 冲突；best-effort）----
echo "[rebuild-xarch] 安装系统工具（ffmpeg/tesseract/poppler/libsndfile，best-effort）..."
conda install -n "$ENV_NAME" -c conda-forge -y \
  ffmpeg=8.1.1 tesseract=5.5.2 poppler libsndfile \
  || echo "[rebuild-xarch][WARN] conda 工具装失败；试系统包 dnf/apt 或让运维装 ffmpeg/poppler/tesseract/libsndfile。"

# ---- 自检：版本必须对齐 x86 ----
echo "[rebuild-xarch] ===== 版本自检 ====="
# 运行入口把环境 lib 放在 LD_LIBRARY_PATH 最前，自检同样设置（torchcodec 要找本环境 FFmpeg 的 libav*）
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python - <<'PY'
import importlib, sys
want = {"daft": "0.7.2", "ray": "2.48.0", "lance": "8.0.1", "pyarrow": "22.0.0", "numpy": "1.26.4"}
ok = True
for m in ["daft", "ray", "lance", "pyarrow", "numpy", "av", "cv2", "data_juicer",
          "transformers", "sentence_transformers"]:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        flag = ""
        if m in want and str(v) != want[m]:
            flag = f"  ❌ 期望 {want[m]}（与 x86 不一致！）"
            ok = False
        print(f"  {m:22} {v}{flag}")
    except Exception as e:
        # transformers/sentence_transformers 是文本 vectorize 硬依赖 → 必检(缺=env失败)，不再当"可选"
        # 静默放过（ARM 曾因此假绿、vectorize 一跑 ModuleNotFoundError）。cv2 仍可选(image_coco 相关)。
        opt = m in ("cv2",)
        print(f"  {m:22} 缺失: {type(e).__name__}{'（可选）' if opt else '  ❌ 核心/向量化缺失'}")
        if not opt:
            ok = False
try:
    import av
    assert hasattr(av, "open"), "PyAV 缺 av.open"
except Exception as e:
    print(f"  PyAV av.open 检查失败: {e}"); ok = False
# torchcodec 可选（未装不判失败）；装了就必须能加载，CUDA 版与 torch+cpu 同装会在这里报错。
import importlib.metadata as _md
try:
    _tc = _md.version("torchcodec")
except _md.PackageNotFoundError:
    _tc = None
if _tc is None:
    print(f"  {'torchcodec':22} 未安装（可选）")
else:
    try:
        from torchcodec.decoders import AudioDecoder  # noqa: F401
        flag = "" if _tc.endswith("+cpu") else "  ❌ 须为 CPU 版（+cpu）"
        ok = ok and not flag
        print(f"  {'torchcodec':22} {_tc}{flag}")
    except Exception as e:
        print(f"  {'torchcodec':22} {_tc} 加载失败: {type(e).__name__}  ❌ 须为 CPU 版（+cpu）"); ok = False
print("[rebuild-xarch]", "✅ 核心版本对齐 x86，可跑 benchmark" if ok else "❌ 有不对齐/缺失，见上方 ❌")
sys.exit(0 if ok else 1)
PY
RC=$?

echo "[rebuild-xarch] 完成。跑 collect："
echo "  export PY=$CONDA_BASE/envs/$ENV_NAME/bin/python   # 若 env 名非默认 xarch 或未激活"
echo "  export VOLC_INPUT_ROW_CAP=2000"
echo "  python scripts/pipelines/run_primary_pipeline.py --help"
exit $RC
