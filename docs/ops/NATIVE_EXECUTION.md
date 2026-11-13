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
TASK=pipeline_text_fineweb_full_min ENGINES=daft_ray PROFILE_NAME=smoke \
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

默认沿用当前Daft执行器，正式入口是Ray，不再默认切换本地native子进程。`VOLC_DEDUP_NATIVE_PROPAGATION=1`仅用于显式本地实验；`0`或不设置使用当前执行器。`eager_barriers[].propagation_backend`记录实际路径。

```bash
python scripts/validation/validate_native_execution.py --out /new/output/directory
```

该脚本做真实2CPU Ray功能验证：count-only是否剪枝、修复后mapper执行／样本输出、两种原生模式、图像大小接线和MinHash默认传播。不是性能测试。
