# 原生算子选择、真实物化与结果近似比较

## 运行选择

通用`runner.run_perf_suite`及`run_pipeline.sh`使用同一配置：

```json
{
  "use_ray": true,
  "operator_mode": "native",
  "official_text_ops": true,
  "official_media_ops": true,
  "output_sample_limit": 16,
  "operator_implementations": {"clean_html_mapper": "udf"}
}
```

`operator_mode=native`优先使用已接入的Daft原生实现；`udf`关闭可切换表达式；`auto`兼容已有`native_expressions`和`native_length_filter`。`operator_implementations`可按算子覆盖native/udf。DJ官方标志只决定剩余UDF来源，不再全局关闭原生选择。没有对应原生实现或参数／输入不支持时保留UDF，结果`operator_execution`逐项记录实际实现与回退原因。

可切换范围：文本正则／标点、长度和词数过滤；图像下载／宽高／宽高比；有`bytes`元数据时的文件大小过滤；`all_keyframes`视频抽帧。没有原生等价实现的解码／模型／PDF等步骤保留真实库UDF。关系型去重／join等算法不随表达式开关替换为Python算法。专用AD媒体引擎路线不由该通用开关控制。

官方文本模式下，默认参数的去邮箱／空白／标点采用DJ等价表达式；HTML等旧原生规则可与DJ存在差异，结果标明不是逐值等价。显式自定义文本参数不被固定原生规则忽略，回退原UDF。原生优先不表示所有步骤都原生，也不表示结果自动等价。

例：

```bash
TASK=pipeline_text_fineweb_minhash_lsh_v1 ENGINES=daft_ray PROFILE_NAME=smoke \
FAIR_PROFILE='{"use_ray":true,"operator_mode":"native","official_text_ops":true,"output_sample_limit":16}' \
bash scripts/pipelines/run_pipeline.sh
```

## 物化和行数

不落盘时，末端流式消费全部选择的输出列，避免只做`count_rows()`时优化器剪掉不改变行数的mapper。`output_rows`为实际消费的行数，仍用于计算选择性／两路接近程度；不要求两路行数强制一致。

`output_observation`包含总行数、Arrow数据量、逐列空值／非空数、数值范围和有限样本预览。默认16条预览；字符串最多512字符、二进制前32字节、列表前8值。它们只帮助定位差异，不证明全量内容一致。Ray输出顺序不固定，只有共同ID的预览才适合逐行对照。

流式缓冲按分区数限制，不保证单个巨大分区的字节上限。统计处理时间`summary_s`包含在不落盘的末端耗时内；因此新物化口径不能和旧count-only数字直接拼表。落盘路径写入已经执行全部列，随后只取有限预览，不另做全量扫描；`statistics_scope=preview_only`，预览耗时另记，不算进原写入耗时。

```bash
python scripts/validation/compare_output_observations.py left-result.json right-result.json \
  --id-field source_doc_id --out comparison.json
```

比较输出行数差值／比例、列统计及共同ID的预览相似度。也接受只有`metrics.output_rows`的DJ／旧结果，明确标成`rows_only`，不虚构未采集的数据统计。不同不会令命令失败；行数相同也不会宣称内容等价。算法特有的身份／有效输出合同继续独立存在，不用行数近似豁免真实运行错误。

## MinHash传播

MinHash 连通分量传播使用调用方的 Daft runner，统一业务入口使用 Ray。实际后端记录在 eager_barriers[].propagation_backend。

```bash
python scripts/validation/validate_native_execution.py --out /new/output/directory
```

该脚本做真实2CPU Ray功能验证：count-only是否剪枝、修复后mapper执行／样本输出、两种原生模式、图像大小接线和MinHash默认传播。不是性能测试。

### 七条用例的社区入口

在仓库根运行。准备数据时按用例表生成 Lance 输入，并将 `VOLC_DE_BENCH_ROOT` 设到含 `fixtures/` 的目录。通用文本、图像入口按算子选择实现，运行结果中的 `operator_execution` 给出实际绑定和回退。两个模式使用同一份输入。归档第一轮的结果表后再测另一模式，避免任务指定的业务输出路径重用。文本 UDF 会使用 KenLM、SentencePiece 和语言识别模型；先按安装说明准备模型，把 DATA_JUICER_MODELS_CACHE 指向含 en.arpa.bin、en.sp.model、lid.176.bin 的目录。

```bash
python scripts/pipelines/run_primary_pipeline.py text --profile smoke --operator-mode udf --out-dir run/text-udf
python scripts/pipelines/run_primary_pipeline.py text --profile smoke --operator-mode native --out-dir run/text-native
```

图像把 `text` 换成 `image`。专用音视频、PDF、自动驾驶和向量入口执行各自 task 声明的处理链。PDF 需预置任务指定的嵌入模型。以 all-MiniLM-L6-v2 为例，将模型目录放在数据根的 models/ 下，运行后核对 n_chunks、document_status_breakdown 和 pdf_failures。Daft 的 Ray runner 设置与算子实现选择相互独立。

自动驾驶 RGB24 基线需要 nuScenes、附带 libx265 的 FFmpeg、公开 Lance、PyAV、Daft/Ray 及 rosbags。B1 Python 源文件固定到维护者提交，入口会核对版本。已有对应文件可直接传给 `--official`。

```bash
git init -q b1-source
git -C b1-source fetch --depth=1 --no-tags --filter=blob:none \
  https://gitcode.com/m0_61709840/lance_lxy.git 502fe16d9303edb1fbd342947512d1d9ee4a1d01
git -C b1-source show FETCH_HEAD:review/media-performance/scripts/common/official.py > official.py
python scripts/pipelines/run_primary_pipeline.py ads --profile smoke \
  --nusc-root "$NUSCENES_ROOT" --official "$PWD/official.py" \
  --tier s0 --sample-count 1 --out-dir run/ads-b1
```

查看 `run/ads-b1/ads/result.json` 内的 `timing.video_processing.b1c` 和 `workflow.routes.b1c.results`，分别核对视频处理窗口和逐目标像素。引擎对照须另备匹配的媒体宿主、引擎和媒体准备工具，并显式传入 `--media-python`、`--media-fork-root` 和 `--media-tools-dir`。该目录须含与宿主版本配套的 `build_ad_video_media_reference.py` 和 `capture_ad_video_media_build_record.py`。

### 向量检索

向量 `run` 默认选 V0。先按任务声明的输入准备 Lance、过滤条件和真值，再用 `--python V0=/path/to/python` 运行。需要增加优化版本时，提供 `--opt-build identity.json --python OPT=/path/to/opt/python`。使用 fbin 输入时，保留行号映射及同序 ID。

以下命令在 Bash 中运行。示例使用项目 Python 环境准备数据和真值，索引构建与检索使用单独构建的 V0 环境。工作目录需位于支持文件页缓存测量的本地文件系统，当前账号须有运行所选资源档的权限。

```bash
set -e
vector_root="$PWD/run/vector-smoke"
mkdir -p "$vector_root/source"
bash scripts/env/build_lance_variant.sh V0 "$vector_root/venv-V0"

cohere_url=https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3
revision=ade45fb52bd549f5e8c065636fe4160a43c2af36
for lang in gn lez mai kv pcd zh-classical; do
  mkdir -p "$vector_root/source/$lang"
  curl -fLsS --retry 2 "$cohere_url/resolve/$revision/$lang/0000.parquet" \
    -o "$vector_root/source/$lang/0000.parquet"
done

entry=scripts/pipelines/run_lance_vector_bench.py
args=(--task tasks/pipeline_lance_vector_search_smoke.json --work-dir "$vector_root/work")
python "$entry" prepare "${args[@]}" --source-dir "$vector_root/source"
python "$entry" conditions "${args[@]}"
python "$entry" truth "${args[@]}"
python "$entry" run "${args[@]}" --machine devbox --python "V0=$vector_root/venv-V0/bin/python" --out "$vector_root/out"
python "$entry" report --out "$vector_root/out"
```

已有固定版本 V0 环境时，可以向 `--python` 提供它的解释器。`failures.json` 记录失败步骤，`report.md` 展示召回及资源校验结果。

正式任务从固定版本的 Cohere v3 分层取 1000 万条库向量和 1000 条查询。按下列命令获取任务需要的公开分片并构建输入。Pilot 使用同样的方法，将 `task` 改为 `tasks/pipeline_lance_vector_search_pilot.json`，另用一个工作目录。

```bash
set -e
entry=scripts/pipelines/run_lance_vector_bench.py
task=tasks/pipeline_lance_vector_search_v1.json
vector_root="$PWD/run/vector-formal"
mkdir -p "$vector_root"
python "$entry" source-files --task "$task" > "$vector_root/source-files.json"
mapfile -t source < <(python -c 'import json, sys; p = json.load(open(sys.argv[1])); print(p["repo"], p["revision"], *p["files"], sep="\n")' "$vector_root/source-files.json")
((${#source[@]} > 2))
includes=()
for shard in "${source[@]:2}"; do includes+=(--include "$shard"); done
python scripts/data/hf_snapshot_download.py "${source[0]}" --revision "${source[1]}" \
  --endpoint https://huggingface.co --local-dir "$vector_root/source" "${includes[@]}"
args=(--task "$task" --work-dir "$vector_root/work")
python "$entry" prepare "${args[@]}" --parquet --source-dir "$vector_root/source"
python "$entry" conditions "${args[@]}"
python "$entry" truth "${args[@]}"
python scripts/pipelines/run_primary_pipeline.py vector --profile cross_arch \
  --work-dir "$vector_root/work" --machine kunpeng950 --out-dir "$vector_root/out"
```

在 AMD 主机上将 `--machine` 改为 `epyc9654`。运行统一入口的 Python 应加载配置登记的 V0，也可显式指定 `--vector-python V0=/path/to/venv-V0/bin/python`。已有配套 fbin 和 ID 文件时，`prepare` 可直接读取该目录，省略 `--parquet`。公开入口测量 V0 的构建和查询指标，优化对比需要另行提供 OPT 环境。
