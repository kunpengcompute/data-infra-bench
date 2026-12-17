"""
Data-Juicer 原生执行路径（DefaultExecutor + 官方算子）。

在本基准架构中的角色：
- 作为 datajuicer_native 引擎的实现，与 daft_ray stand-in 形成对照基线；
- 将 task pipeline 转为 DJ process YAML，通过 DefaultExecutor 在 JSONL 镜像上运行；
- 从 stdout/stderr 及 work_dir 日志解析各 OP 耗时，失败时均分 executor_run_s 作为 fallback；
- 输出与 Daft 路径一致的 metrics 结构，便于跨引擎横向对比。
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import yaml

from paths import de_bench_root, dj_source_root, outputs_dir
from registry import OPERATOR_CATALOG, pipeline_media_key, step_dj_ops
from runner.timing_utils import (
    align_dj_ops_to_pipeline,
    build_dj_timing_breakdown,
    measure_jsonl_read_s,
    merge_timing_metrics,
    parse_dj_op_timings_from_logs,
    parse_dj_op_timings_from_text,
)


def _candidate_model_cache_dirs() -> list[Path]:
    root = de_bench_root()
    dirs: list[Path] = []
    env_cache = os.environ.get("DATA_JUICER_MODELS_CACHE")
    if env_cache:
        dirs.append(Path(env_cache).expanduser())
    dirs.extend([
        root / "models",
        root.parent / "de_bench" / "models",
        Path.home() / ".cache" / "data_juicer" / "models",
    ])
    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


# 依赖离线模型文件的 DJ 算子：模型缺失时 DJ 不报错，只是打不出分 → 行被全过滤 → out=0
# 而 status 仍是 ok（输入有行、输出 0 行）。故这些算子在场时必须 loud fail。
_DJ_MODEL_DEPENDENT_OPS = {"language_id_score_filter": "lid.176.bin"}


def _ensure_dj_model_cache_env(pipeline: list[dict[str, Any]] | None = None) -> None:
    """把 DJ 的模型加载指向离线缓存；pipeline 用到模型算子却找不到缓存时 loud fail。

    以前找不到就静默返回，DJ 继续跑、language_id_score_filter 给所有行打 0 分、
    min_score=0.6 把它们全过滤掉，最后 status=ok / output_rows=0 —— 失败被包装成成功（不允许）。
    """
    for d in _candidate_model_cache_dirs():
        if (d / "lid.176.bin").is_file():
            os.environ["DATA_JUICER_MODELS_CACHE"] = str(d)
            return

    needed = sorted({
        op for op in (step_dj_ops(s) for s in (pipeline or []))
        if op in _DJ_MODEL_DEPENDENT_OPS
    })
    if not needed:
        return  # 本 pipeline 不用模型算子，缓存缺失无害
    files = sorted({_DJ_MODEL_DEPENDENT_OPS[op] for op in needed})
    cands = "\n  ".join(str(d) for d in _candidate_model_cache_dirs())
    raise RuntimeError(
        f"DJ 模型缓存未找到（需要 {files}，因 pipeline 含 {needed}）。已查候选：\n  {cands}\n"
        "缺模型时 DJ 不会报错，只会把所有行过滤掉（output_rows=0）→ 必须先修好再跑。"
        "设 DATA_JUICER_MODELS_CACHE 指向含该文件的目录。"
    )


def ensure_dj_html_parser(pipeline: list[dict[str, Any]] | None = None) -> None:
    """pipeline 含 clean_html_mapper 时，确认 DJ 用的 selectolax.parser 可导入，否则 loud fail。

    DJ 1.5.2 未声明 selectolax 依赖，而 selectolax 1.0 起移除了 parser 模块：clean_html 每批都报错，
    skip_op_error 把整批样本丢掉，最后只剩 output_rows=0 的报错，看不出是依赖版本问题。
    """
    if "clean_html_mapper" not in {step_dj_ops(s) for s in (pipeline or [])}:
        return
    try:
        import selectolax.parser  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "DJ clean_html_mapper 需要 selectolax.parser（selectolax<1.0；已验证版本 0.4.10，见 "
            f"deploy/requirements-cross-arch.txt），当前环境导入失败：{exc}") from exc


def _ensure_data_juicer_importable() -> None:
    """确保可 import data_juicer。**pip 包优先**，源码树只作显式/兜底来源。

    口径来自 deploy/benchmark_env_pins.yml：xarch 与 xdj 都钉 `py-data-juicer: 1.5.2`(pip)。
    `scripts/env/patch_dj_audio_torchcodec.py` 也是打在 `import data_juicer` 拿到的那份上。
    所以 **pip 1.5.2 才是两机两环境的权威实现**。

    ⚠️ 别再把源码树排在前面：ARM 的 xdj 缺 pip DJ，源码树优先会让它悄悄换成一份版本未知的
    vendored 代码，而 x86 仍用 pip → 两机跑的不是同一份 DJ。document_minhash_deduplicator
    是 divergent 算子，这种漂移会直接毁掉跨架构对比。

    显式指定 VOLC_DJ_SOURCE_ROOT 时才用源码树（本地开发/调试 DJ 源码的场景）。
    """
    forced = os.environ.get("VOLC_DJ_SOURCE_ROOT", "").strip()
    if forced:
        root = dj_source_root()
        if root is None:
            raise RuntimeError(f"VOLC_DJ_SOURCE_ROOT={forced} 不是目录")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        print(f"[dj_native][WARN] 按 VOLC_DJ_SOURCE_ROOT 使用源码树 {root}"
              "（非 pin 文件口径，跨架构对比前请确认两机同源）", file=sys.stderr)
        return

    try:
        import data_juicer  # noqa: F401
        return  # pip 包 = benchmark_env_pins.yml 的权威来源
    except ImportError:
        pass

    root = dj_source_root()
    if root is not None:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        print(f"[dj_native][WARN] 本环境未装 pip 包 py-data-juicer，回退到源码树 {root}。"
              "这偏离 deploy/benchmark_env_pins.yml(py-data-juicer 1.5.2)，"
              "跨架构结果不可与 pip 环境合表。请修环境后重跑。", file=sys.stderr)
        return

    raise RuntimeError(
        "data-juicer 不可导入：未装 pip 包 py-data-juicer，也找不到源码树。"
        f"源码树候选：$VOLC_DJ_SOURCE_ROOT、{de_bench_root() / 'data-juicer-main'}、"
        f"{de_bench_root().parent / 'de_bench' / 'data-juicer-main'}。"
        "正解是按 pin 文件装 pip 包：pip install --no-deps py-data-juicer==1.5.2"
    )


# DJ 文件产出型视频算子：不传输出目录会 AssertionError("save_dir must be specified ...")。
# benchmark 只测算子成本，产物落 scratch 目录即可（不校验最终输出）。
_DJ_VIDEO_SAVE_DIR_OPS = {
    "video_split_by_scene_mapper",
    "video_split_by_key_frame_mapper",
    "video_split_by_duration_mapper",
}

# sink（write_lance）不是 DJ 算子：塞进 process yaml 会在 DJ 算子注册表里 KeyError。
# 两层 runner（two_layer_pipeline / two_layer_audio / two_layer_video_segments）都显式跳过 sink，
# 这里补齐单层 DJ 的同一处理。elapsed 口径也因此与 daft 侧对齐——daft 的
# _write_lance_in_elapsed 默认不把末尾写盘计入公平 elapsed。
_DJ_SINK_OPS = {"write_lance"}


def _apply_row_cap(jsonl_path: Path, work_dir: Path) -> tuple[Path, int | None]:
    """按 VOLC_INPUT_ROW_CAP 截断 JSONL，返回 (实际用的路径, 生效行数|None)。

    与 daft 侧 pipeline_builder 的 `df.limit(cap)` 严格同语义：取**前 N 行**（mirror 由
    build_dedup_fixture / build_lance_fixture 从同一份 lance 顺序导出，行序一致）。
    未设或非正数 → 原样返回全量路径，不改既有行为。
    """
    raw = os.environ.get("VOLC_INPUT_ROW_CAP", "").strip()
    if not raw:
        return jsonl_path, None
    try:
        cap = int(raw)
    except ValueError:
        return jsonl_path, None
    if cap <= 0:
        return jsonl_path, None

    capped = work_dir / f"input_cap{cap}.jsonl"
    n = 0
    with open(jsonl_path, encoding="utf-8") as src, open(capped, "w", encoding="utf-8") as dst:
        for line in src:
            if n >= cap:
                break
            dst.write(line)
            n += 1
    return capped, n


def strip_sink_steps(
    pipeline: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把 sink 步骤从 pipeline 里剥出来，返回 (body, sinks)。

    判定优先按算子目录的 category=="sink"，退回按名字（_DJ_SINK_OPS）。
    body 用于 DJ process yaml 与 operator_timings；sinks 只做记录（DJ 不执行入湖）。
    """
    body: list[dict[str, Any]] = []
    sinks: list[dict[str, Any]] = []
    for step in pipeline:
        dj_ops = step_dj_ops(step)
        meta = OPERATOR_CATALOG.get(dj_ops)
        is_sink = dj_ops in _DJ_SINK_OPS or (
            meta is not None and getattr(meta, "category", None) == "sink"
        )
        (sinks if is_sink else body).append(step)
    return body, sinks


def build_dj_process_list(pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    将 task pipeline 转为 Data-Juicer process 列表格式。

    每步形如 {dj_ops_name: params_dict}，供 dj_process.yaml 的 process 字段使用。
    文件产出型视频算子（切分/抽帧）若未指定输出目录，自动注入 scratch 目录。
    """
    scratch = outputs_dir() / "dj_media_scratch"
    process: list[dict[str, Any]] = []
    for idx, step in enumerate(pipeline):
        dj_ops = step_dj_ops(step)
        params = dict(step.get("params") or {})
        if dj_ops in _DJ_VIDEO_SAVE_DIR_OPS and "save_dir" not in params:
            d = scratch / f"{idx}_{dj_ops}"
            d.mkdir(parents=True, exist_ok=True)
            params["save_dir"] = str(d)
        elif dj_ops == "video_extract_frames_mapper" and "frame_dir" not in params:
            d = scratch / f"{idx}_{dj_ops}"
            d.mkdir(parents=True, exist_ok=True)
            params["frame_dir"] = str(d)
        process.append({dj_ops: params})
    return process


# jsonargparse(DJ init_configs)对「同名算子重复出现」的 Dict/List 参数会跨实例累积/传播:
# 实测 audio_asr_prep 里第3个 audio_ffmpeg_wrapped_mapper(atrim)的 filter_kwargs 被并入了
# 前一个(silenceremove)的键,global_args 也被传播到本没设它的算子 → ffmpeg 收到非法参数、整批崩。
# 我们 build_dj_process_list 产出的 per-op 参数才是正确来源;init_configs 后按它把这些键还原回去。
_CONTAMINATABLE_OP_KEYS = ("filter_kwargs", "global_args")


def restore_op_params(cfg: Any, dj_process: list[dict[str, Any]]) -> None:
    """覆盖修正:把 init_configs 解析后被 jsonargparse 串掉的算子参数还原成原始 per-op 值。"""
    parsed = getattr(cfg, "process", None)
    if not parsed or len(parsed) != len(dj_process):
        return
    for parsed_entry, orig_entry in zip(parsed, dj_process):
        if not isinstance(parsed_entry, dict) or not isinstance(orig_entry, dict):
            continue
        (op_name, orig_params), = orig_entry.items()
        parsed_params = parsed_entry.get(op_name)
        if not isinstance(parsed_params, dict):
            continue
        # 先清掉「会被污染」的键(我们没设的归 None,避免跨算子残留),再把原始参数原样覆盖回去。
        for k in _CONTAMINATABLE_OP_KEYS:
            if k in parsed_params:
                parsed_params[k] = orig_params.get(k)
        for k, v in orig_params.items():
            parsed_params[k] = v


def _write_dj_config(
    *,
    dataset_path: Path,
    export_path: Path,
    process: list[dict[str, Any]],
    text_field: str,
    np: int,
    work_dir: Path,
    media_key: str | None = None,
) -> Path:
    """生成 DefaultExecutor 所需的 dj_process.yaml 配置文件并返回路径。

    media_key 为 'videos'/'audios' 时，额外写入 DJ 多模态字段键（video_key/audio_key），
    使媒体算子在 file_manifest（含 videos/audios 字段的 JSONL）上运行。
    """
    cfg = {
        "project_name": "data-infra-bench",
        "dataset_path": str(dataset_path),
        "export_path": str(export_path),
        "text_keys": text_field,
        "np": np,
        # DJ 默认 auto_op_parallelism=True 会按整机核数给每个算子自动算 num_proc(实测=320),
        # 覆盖掉我们设的 np → 媒体 ffmpeg 算子高并发下成片失败(audio silenceremove/atrim 全样本崩)。
        # 关掉它,让 DJ 老实用我们要求的 np(并发可控,对 benchmark 也更正确)。
        "auto_op_parallelism": False,
        "executor_type": "default",
        "use_cache": False,
        "use_checkpoint": False,
        "open_tracer": False,
        "work_dir": str(work_dir),
        "process": process,
    }
    # 与 DJ config_all.yaml 默认键一致：video_key='videos' / audio_key='audios'
    if media_key == "videos":
        cfg["video_key"] = "videos"
    elif media_key == "audios":
        cfg["audio_key"] = "audios"
    elif media_key == "images":
        cfg["image_key"] = "images"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / "dj_process.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return cfg_path


def _build_operator_timings(
    *,
    pipeline: list[dict[str, Any]],
    parsed_ops: list[dict[str, Any]],
    executor_run_s: float,
) -> list[dict[str, Any]]:
    """
    将解析出的 OP 耗时对齐到 pipeline 顺序，构建 operator_timings 列表。

    若日志解析不足（parsed_ops 为空），则均分 executor_run_s 作为 estimated_even_split fallback。
    """
    aligned = align_dj_ops_to_pipeline(parsed_ops, pipeline, step_dj_ops_fn=step_dj_ops)
    source = "data_juicer_log"
    items = aligned if aligned else []

    if not items:
        source = "estimated_even_split"
        items = [
            {
                "dj_ops": step_dj_ops(step),
                "order": idx,
                "elapsed_s": executor_run_s / max(len(pipeline), 1),
            }
            for idx, step in enumerate(pipeline)
        ]

    operator_timings: list[dict[str, Any]] = []
    for item in items:
        dj_ops = item["dj_ops"]
        meta = OPERATOR_CATALOG.get(dj_ops)
        elapsed_s = float(item["elapsed_s"])
        operator_timings.append(
            {
                "dj_ops": dj_ops,
                "category": meta.category if meta else "unknown",
                "order": item["order"],
                "elapsed_s": elapsed_s,
                "source": source,
                "layer_timings": {
                    "ray_s": None,
                    "lance_s": None,
                    "daft_s": None,
                    "executor_s": elapsed_s,
                    "unattributed_s": 0.0,
                },
                "timing_method": source,
            }
        )
    return operator_timings


def _write_run_output_lance(export_path: Path, out: Path) -> dict[str, Any]:
    """DJ 导出 JSONL → 本次运行目录下的 Lance（去掉 DJ 内部 __dj__* 字段）。"""
    import json as _json

    import lance
    import pyarrow as pa

    if not export_path.is_file():
        raise FileNotFoundError(f"DJ export missing although include_output_export=true: {export_path}")
    rows = []
    with open(export_path, encoding="utf-8") as f:
        for line in f:
            rec = _json.loads(line)
            rows.append({k: v for k, v in rec.items() if not k.startswith("__dj__")})
    ds = lance.write_dataset(pa.Table.from_pylist(rows), str(out), mode="create")
    return {"path": str(out), "format": "lance", "version": int(ds.version), "rows": len(rows),
            "written_by": "datajuicer_native", "derived_from": str(export_path)}


def run_datajuicer_native(
    task: dict[str, Any],
    resolved_input: dict[str, Any],
    cluster_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    运行 Data-Juicer DefaultExecutor 并收集完整性能指标。

    要求 resolved_input 含有效 jsonl_path（Lance 输入的 JSONL 镜像）。
    """
    # 必须在 import data_juicer 之前设好 DATA_JUICER_MODELS_CACHE（DJ 在导入期读它）
    _ensure_dj_model_cache_env(task.get("pipeline") or [])
    ensure_dj_html_parser(task.get("pipeline") or [])
    _ensure_data_juicer_importable()
    from data_juicer.config import init_configs
    from data_juicer.core import DefaultExecutor

    profile = cluster_profile or {}
    pipeline_full = task.get("pipeline") or []
    if not pipeline_full:
        raise ValueError("task.pipeline must contain at least one operator step")
    # 末尾 write_lance sink 交给 runner，不进 DJ process yaml（DJ 无此算子 → KeyError）
    pipeline, sink_steps = strip_sink_steps(pipeline_full)
    if not pipeline:
        raise ValueError("task.pipeline 剥掉 sink 后没有可执行算子")

    # --- 阶段 1：校验输入与准备运行目录 ---
    jsonl_path = resolved_input.get("jsonl_path")
    if jsonl_path is None or not Path(jsonl_path).is_file():
        raise FileNotFoundError(
            "datajuicer_native requires JSONL mirror. "
            "Prepare input with scripts/data/primary7_datasets.py or supply input.jsonl_mirror."
        )

    # 媒体 pipeline：用 DJ 多模态键（videos/audios），text_keys 退回默认 'text'
    media_key = pipeline_media_key(pipeline)
    text_field = "text" if media_key else resolved_input.get("field", "text")
    input_rows = int(resolved_input.get("rows") or 0)
    np = int(profile.get("dj_np") or profile.get("ray_num_cpus") or 64)
    skip_export = not bool(profile.get("include_output_export", False))

    run_root = outputs_dir() / "dj_native_runs"
    run_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="dj_", dir=str(run_root)))

    # 两引擎输入必须等行数：daft 侧在 pipeline_builder 用 df.limit(VOLC_INPUT_ROW_CAP)。
    # DJ 侧此前完全不认这个变量 → sweep 设 cap=2000 时 daft 跑 2000 行、DJ 跑全量 10 万行，
    # 两边数字放同一张表就是假对比。这里按同样的「取前 N 行」语义截断 JSONL（mirror 与
    # lance 同源同序），截断在计时之外完成，不进 elapsed。
    jsonl_path, capped_rows = _apply_row_cap(Path(jsonl_path), work_dir)
    if capped_rows is not None:
        input_rows = capped_rows

    export_path = work_dir / "export.jsonl"
    dj_process = build_dj_process_list(pipeline)
    cfg_path = _write_dj_config(
        dataset_path=Path(jsonl_path),
        export_path=export_path,
        process=dj_process,
        text_field=text_field,
        np=np,
        work_dir=work_dir,
        media_key=media_key,
    )

    api_timings: dict[str, Any] = {
        "data_juicer": {},
        "jsonl": {"api": "dataset_path (JSONL load inside DefaultExecutor)", "path": str(jsonl_path)},
    }

    # --- 阶段 2：初始化 DJ 配置（init_configs） ---
    old_argv = sys.argv
    old_cwd = os.getcwd()
    try:
        os.chdir(str(work_dir))
        sys.argv = ["dj-process", "--config", str(cfg_path)]
        t0 = time.perf_counter()
        cfg = init_configs()
        api_timings["data_juicer"]["init_configs_s"] = time.perf_counter() - t0
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)

    # 修正 jsonargparse 对重复同名算子 Dict/List 参数的串扰(见 restore_op_params 注释)。
    restore_op_params(cfg, dj_process)

    # --- 阶段 3：创建 DefaultExecutor ---
    t0 = time.perf_counter()
    executor = DefaultExecutor(cfg)
    api_timings["data_juicer"]["executor_init_s"] = time.perf_counter() - t0

    # --- 阶段 4：JSONL 冷读探针（类比 Daft 路径的 Lance read baseline） ---
    jsonl_rows, jsonl_read_measured_s = measure_jsonl_read_s(jsonl_path)
    api_timings["jsonl"]["read_measured_s"] = jsonl_read_measured_s
    api_timings["jsonl"]["rows_measured"] = jsonl_rows

    # --- 阶段 5：执行 executor.run() 并捕获 stdout/stderr ---
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    t0 = time.perf_counter()
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        dataset = executor.run(skip_export=skip_export)
    executor_run_s = time.perf_counter() - t0
    api_timings["data_juicer"]["executor_run_s"] = executor_run_s
    api_timings["data_juicer"]["skip_export"] = skip_export
    api_timings["data_juicer"]["export_path"] = str(export_path)

    # --- 阶段 6：统计输出行数 ---
    t0 = time.perf_counter()
    output_rows = len(dataset)
    dataset_len_s = time.perf_counter() - t0
    api_timings["data_juicer"]["dataset_len_s"] = dataset_len_s

    # 有输入却零输出 = 静默失败（模型缺失/算子配错都会这样，DJ 自身不报错）。
    # golden 的 defaults.allow_empty=false 是同一口径；这里提前在 runner 层拦掉，
    # 免得 status=ok 的空结果流进 sweep 曲线。确需允许空输出时显式开 allow_empty_output。
    if input_rows > 0 and output_rows == 0 and not profile.get("allow_empty_output"):
        raise RuntimeError(
            f"DJ 输出 0 行（输入 {input_rows} 行）：pipeline 把所有样本都过滤掉了。"
            "常见原因是模型/资源缺失导致 filter 打不出分（如 language_id_score_filter 缺 "
            "lid.176.bin）。work_dir 保留现场："
            f"{work_dir}。确属预期请在 cluster_profile 设 allow_empty_output=true。"
        )

    # --- 阶段 7：日志解析 — 从捕获输出与 work_dir 文件提取 OP 耗时 ---
    captured = stdout_buf.getvalue() + "\n" + stderr_buf.getvalue()
    # 优先从 stdout/stderr 文本解析 "OP [name] Done in X.XX" 行
    parsed_ops = parse_dj_op_timings_from_text(captured)
    if len(parsed_ops) < len(pipeline):
        # 文本不足时，递归扫描 work_dir 下所有日志文件
        parsed_ops = parse_dj_op_timings_from_logs(str(work_dir))
    if len(parsed_ops) < len(pipeline):
        # 仍不足则合并两路结果（按 dj_ops 去重，保留较新条目）
        merged = {x["dj_ops"]: x for x in parsed_ops}
        for item in parse_dj_op_timings_from_text(captured):
            merged[item["dj_ops"]] = item
        for item in parse_dj_op_timings_from_logs(str(work_dir)):
            merged[item["dj_ops"]] = item
        parsed_ops = sorted(merged.values(), key=lambda x: x["order"])

    operator_timings = _build_operator_timings(
        pipeline=pipeline,
        parsed_ops=parsed_ops,
        executor_run_s=executor_run_s,
    )

    # --- 阶段 8：汇总总耗时与 timing_breakdown（含 JSONL read 拆分） ---
    init_s = float(api_timings["data_juicer"]["init_configs_s"]) + float(
        api_timings["data_juicer"]["executor_init_s"]
    )
    elapsed_s = init_s + executor_run_s + dataset_len_s

    timing_breakdown = build_dj_timing_breakdown(
        total_s=elapsed_s,
        init_s=init_s,
        executor_run_s=executor_run_s,
        dataset_len_s=dataset_len_s,
        operator_timings=operator_timings,
        jsonl_read_s=jsonl_read_measured_s,
        jsonl_read_measured_s=jsonl_read_measured_s,
    )

    # 末尾 sink 不是 DJ 算子；导出开着时由 runner 把本次导出落成**本次运行独有**的 Lance，
    # 供 golden 只读本次 DJ 的产物（不读任务固定 sink 路径，那里可能是别的引擎/轮次写的）。
    # 不计入 elapsed，与 DJ 侧默认不计 sink 写盘的口径一致。
    run_outputs: dict[str, Any] = {}
    if sink_steps and not skip_export:
        t0 = time.perf_counter()
        run_outputs["main"] = _write_run_output_lance(export_path, work_dir / "run_output_main.lance")
        api_timings["data_juicer"]["run_output_write_s"] = time.perf_counter() - t0

    metrics = {
        "elapsed_s": elapsed_s,
        "input_rows": input_rows,
        "output_rows": output_rows,
        "pipeline_ops": [step_dj_ops(s) for s in pipeline],
        "impl": "native",
        "runner_backend": "datajuicer_default",
        "dataset_uri": str(jsonl_path),
        "stage_elapsed_s": [x["elapsed_s"] for x in operator_timings],
        "dj_work_dir": str(work_dir),
        # 审计用：DJ 侧没执行的 sink（与 daft 侧默认不计写盘的 elapsed 口径一致）
        "sink_ops_skipped": [step_dj_ops(s) for s in sink_steps],
        # 审计用：VOLC_INPUT_ROW_CAP 是否生效（None=跑全量）。对比两引擎时必须相等。
        "input_row_cap": capped_rows,
    }
    if run_outputs:
        metrics["run_outputs"] = run_outputs
    return merge_timing_metrics(
        metrics,
        operator_timings=operator_timings,
        api_timings=api_timings,
        timing_breakdown=timing_breakdown,
    )
