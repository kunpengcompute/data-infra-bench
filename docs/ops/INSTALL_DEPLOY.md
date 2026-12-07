# 安装部署指南

本文说明如何在 benchmark 主机上安装运行环境。同一套命令适用于 ARM（aarch64）与 x86_64。

## 1. 环境结构

| 环境 | 引擎 | 用途 |
|---|---|---|
| `xarch` | `daft_ray` | Daft / Ray / Lance 主线；canonical 输入构建、两层媒体链、扩展链 |
| `xdj` | `datajuicer_native` | Data-Juicer baseline；DJ 1.5.2 媒体算子需要 PyAV 11，因此与 `xarch` 隔离 |

`xarch` 名称表示 cross-arch，与机器架构无关；架构以 `uname -m` 与结果 JSON 的 `arch` 字段为准。

锁定版本（权威来源：`deploy/benchmark_env_pins.yml`、`pyproject.toml`、`uv.lock`）：

| 项 | `xarch` | `xdj` |
|---|---|---|
| Python | 3.11.18 | 3.11.18 |
| Daft | 0.7.2 | 0.7.2 |
| Ray | 2.48.0 | 2.48.0 |
| Lance（`pylance`） | 8.0.1 | 8.0.1 |
| PyArrow | 22.0.0 | 22.0.0 |
| NumPy | 1.26.4 | 1.26.4 |
| Data-Juicer | 1.5.2 | 1.5.2 |
| PyAV | 17.1.0 | 11.0.0 |
| FFmpeg | 8.1.1 | 6.1.2 |
| torch / torchcodec | 2.12.0+cpu / 0.14.0+cpu | 2.12.0+cpu / 0.14.0+cpu |

两个环境的 PyAV 与 FFmpeg 版本由各自依赖闭包决定，不得强行统一；其余 Python 包 `xdj` 从 `xarch` 复制，版本相同。torch 与 torchcodec 须为 CPU 版（`+cpu`，取自 PyTorch CPU 索引）：PyPI 上的 torchcodec 按 CUDA 版 torch 编译，与 torch+cpu 同装时无法加载。

## 2. 目录与环境变量

| 项 | 说明 |
|---|---|
| 仓库 | 任意检出路径，下文记为 `<repo>` |
| `VOLC_DE_BENCH_ROOT` | 数据根，下含 `raw/`、`fixtures/`、`bench-results/` |
| `DATA_JUICER_MODELS_CACHE` | DJ 离线模型目录（`lid.176.bin`、KenLM、SentencePiece 等）；默认 `$VOLC_DE_BENCH_ROOT/models` |
| `DAFT_PY` / `DJ_PY` | 两个引擎的解释器路径；不使用 `xarch` / `xdj` 环境名时设置 |
| `PIP_ARGS` | 安装脚本的 pip 索引参数；未设置时使用阿里云 PyPI 镜像，`PIP_ARGS=` 为空时使用 pip 默认索引 |
| `TORCH_FIND_LINKS` | 安装脚本取 CPU 版 torch / torchcodec 的位置；默认阿里云 PyTorch CPU 源，源不稳定时可指向预先下载好 wheel 的本地目录 |

## 3. 安装

### 3.1 获取代码

```bash
git clone https://gitcode.com/boostkit/data-infra-bench.git <repo>
cd <repo>
```

### 3.2 conda

主机上没有 conda 时先安装 Miniforge：

```bash
curl -L -o /tmp/Miniforge3.sh \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash /tmp/Miniforge3.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda config --add channels conda-forge
conda config --set auto_activate_base false
```

### 3.3 方式一：conda 环境脚本

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
bash scripts/env/rebuild_xarch.sh                              # 建 xarch；已存在时加 FORCE_RECREATE=1
SRC=xarch DST=xdj FORCE_RECREATE=1 bash scripts/env/setup_dj_av11_env.sh
```

| 脚本 | 行为 |
|---|---|
| `rebuild_xarch.sh` | 创建 Python 3.11.18 环境，按锁定版本安装 Daft/Ray/Lance/DJ 适配包/媒体/PDF/向量化依赖与 conda-forge 系统工具，并自检核心版本 |
| `setup_dj_av11_env.sh` | 以 `xarch` 的 Python 版本（须为 3.11）与包版本为基础创建 `xdj`，替换为 `av=11.0.0` 与对应 FFmpeg，固定 `selectolax==0.4.10`（DJ `clean_html_mapper` 需要），应用 DJ 音频的 torchcodec 版本补丁，并做导入自检 |

### 3.4 方式二：uv 与锁文件

`uv.lock` 锁定 Python 包；FFmpeg、Tesseract、Poppler 与 libsndfile 由 conda 或系统包提供。`xarch` 与 `xdj` 的 extra 不得装入同一环境。

```bash
python -m pip install --upgrade uv

conda create -n xarch -c conda-forge -y python=3.11 pip
conda activate xarch
UV_PROJECT_ENVIRONMENT=.venv-xarch uv sync --locked --python "$(command -v python)" \
  --extra xarch --extra daft-vector --extra dev
export DAFT_PY="$PWD/.venv-xarch/bin/python"

conda create -n xdj -c conda-forge -y python=3.11 pip
conda install -n xdj -c conda-forge -y ffmpeg=6.1.2 pkg-config
conda activate xdj
PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig" \
LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
UV_PROJECT_ENVIRONMENT=.venv-xdj uv sync --locked --python "$(command -v python)" --extra dj
export DJ_PY="$PWD/.venv-xdj/bin/python"
```

可选 extra：`vision-optional`（torchvision、scenedetect、imagededup）、`video-codec`（torchcodec）。

`uv.lock` 中的 torch 与 torchcodec 取自 PyPI，不是 CPU 版；`dj` extra 的 transformers / sentence-transformers 版本也与方式一构建的 `xdj` 不同。基准对比以方式一（`deploy/benchmark_env_pins.yml`）为准。

### 3.5 系统工具

`rebuild_xarch.sh` 已在 `xarch` 中安装 conda-forge 的 `ffmpeg=8.1.1`、`tesseract=5.5.2`、`poppler`、`libsndfile`。使用方式二或 conda 求解失败时，改用系统包：

```bash
sudo dnf install -y ffmpeg poppler-utils tesseract libsndfile                    # openEuler / CentOS
sudo apt-get install -y ffmpeg poppler-utils tesseract-ocr libsndfile1           # Ubuntu / Debian
```

系统工具不得与 PyAV 放在同一个 `conda create` 事务中安装。生成 AD 视频 rosbag 的主机还需要带 `libx265` 的 ffmpeg。

### 3.6 运行期环境变量

写入两个环境的激活脚本：

```bash
CB="$(conda info --base)"
for ENV in xarch xdj; do
  mkdir -p "$CB/envs/$ENV/etc/conda/activate.d"
  cat > "$CB/envs/$ENV/etc/conda/activate.d/data-infra-bench.sh" <<EOF
export VOLC_DE_BENCH_ROOT=/path/to/data_root
export DATA_JUICER_MODELS_CACHE=/path/to/data_root/models
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
EOF
done
```

DJ 离线模型可用 `bash scripts/data/setup_real_text_models.sh` 预取到 `DATA_JUICER_MODELS_CACHE`。

## 4. 验收

### 4.1 版本核对

```bash
CB="$(conda info --base)"
python3 scripts/env/check_env_pins.py --env xarch --python "$CB/envs/xarch/bin/python"
python3 scripts/env/check_env_pins.py --env xdj   --python "$CB/envs/xdj/bin/python"
```

两条命令均须输出“全部符合 pin”。`xdj` 另须满足：`av == 11.0.0`、`av.open` 存在、`VideoCodecContext.close` 存在。

### 4.2 静态检查与单元测试

```bash
python3 scripts/validation/check_op_sources.py
python3 scripts/validation/check_golden_acceptance.py
"$CB/envs/xarch/bin/python" -m pytest tests/ -q
```

### 4.3 链路冒烟

准备好数据根（[../data/REAL_DATA_BENCHMARK.md](../data/REAL_DATA_BENCHMARK.md)）后执行：

```bash
PROFILE_NAME=smoke ROUNDS=1 bash scripts/validation/run_canonical_media_regression.sh
```

该门禁运行 `core_dual_engine` 与 `legacy_media_file_manifest` 两组任务的双引擎冒烟，全部任务无失败即通过。结果写入 `$VOLC_DE_BENCH_ROOT/bench-results`。冒烟通过只表示链路可运行，不代表性能或产物正确性。

## 5. 常见问题

| 现象 | 处理 |
|---|---|
| `set VOLC_DE_BENCH_ROOT` | 设置数据根环境变量（§2） |
| 找不到 `xarch` / `xdj` | 检查 `conda info --base`；或用 `DAFT_PY` / `DJ_PY` 指定解释器 |
| 版本与锁定不一致 | 用 `check_env_pins.py` 定位；按 §3 重建环境，不在现有环境上手工升级 |
| DJ 文本算子 `output_rows=0` 且 `status=ok` | `DATA_JUICER_MODELS_CACHE` 中缺 `lid.176.bin` 等模型，DJ 不报错而是过滤掉全部行；补齐模型后重跑 |
| `No module named data_juicer` | 安装 `py-data-juicer==1.5.2`（`--no-deps`）；依赖缺失时重建 `xdj` |
| `import av` 成功但无 `av.open` | PyAV 安装损坏，重建对应环境 |
| `import lance` 报 `CXXABI` 版本缺失 | 系统 libstdc++ 过旧；把环境的 `lib/` 加到 `LD_LIBRARY_PATH` 前部 |
| pip 无法访问镜像 | 设置 `PIP_ARGS`，例如 `PIP_ARGS="-i https://pypi.org/simple"` |
| torchcodec 导入失败 | torchcodec 仅用于可选视频解码路径；禁用对应算子不影响文本、图像与 PDF 主链 |
