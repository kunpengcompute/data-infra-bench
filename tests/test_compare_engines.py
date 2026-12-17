"""双引擎对比工具:聚合/透视/比值逻辑。纯函数,dev 真跑(造合成 result JSON)。"""
from __future__ import annotations

import json

from scripts.capture import compare_engines as eng


def _write(d, task, engine, status, in_r, out_r, elapsed):
    d.mkdir(parents=True, exist_ok=True)
    fn = d / f"{task}__{engine}__x.json"
    fn.write_text(json.dumps({
        "task_id": task, "engine_id": engine, "status": status,
        "metrics": {"input_rows": in_r, "output_rows": out_r, "elapsed_s": elapsed},
    }), encoding="utf-8")


def test_arch_and_engine_detection():
    assert eng._arch("/x/outputs/small24_real_min/aarch64_xx/a.json") == "ARM"
    assert eng._arch("/x/outputs/p1_djnative_x86_64_0625/a.json") == "x86"
    assert eng._engine_short("daft_ray") == "daft"
    assert eng._engine_short("datajuicer_native") == "dj"


def test_pivot_and_ratio(tmp_path):
    arm = tmp_path / "dual_aarch64"
    x86 = tmp_path / "dual_x86_64"
    # 已对齐文本任务两引擎都有(fineweb):daft 慢、dj 快 → 出比值
    _write(arm, "pipeline_text_fineweb_full_min@v0", "daft_ray", "ok", 20000, 19981, 52.0)
    _write(arm, "pipeline_text_fineweb_full_min@v0", "datajuicer_native", "ok", 20000, 19988, 26.0)
    _write(x86, "pipeline_text_fineweb_full_min@v0", "daft_ray", "ok", 20000, 19981, 40.0)
    _write(x86, "pipeline_text_fineweb_full_min@v0", "datajuicer_native", "ok", 20000, 19988, 20.0)
    # minhash:实现分歧任务,比值应标 ⚠ 而非数字
    _write(arm, "pipeline_text_fineweb_minhash_lsh@v1", "daft_ray", "ok", 20000, 19991, 420.0)
    _write(arm, "pipeline_text_fineweb_minhash_lsh@v1", "datajuicer_native", "ok", 20000, 19997, 33.0)

    recs = eng.collect([str(arm), str(x86)])
    assert len(recs) == 6

    # 最快 ok 选取
    d = eng._fastest_ok(recs, "pipeline_text_fineweb_full_min@v0", "ARM", "daft")
    assert d["elapsed"] == 52.0

    md = eng.render(recs)
    # 已对齐任务:daft/dj = 52/26 = 2.00×
    assert "2.00×" in md
    # 跨架构段:daft ARM/x86 = 52/40 = 1.30×
    assert "1.30×" in md
    # minhash 分歧任务:比值标 ⚠分歧,且有脚注
    assert "⚠分歧" in md
    assert "实现分歧" in md
    assert "minhash" in md
    assert "Pipeline 语义 / 公平范围标注" in md
    assert "implementation_divergent" in md


def test_formal_pipeline_scope_labels_core_and_daft_only(tmp_path):
    d = tmp_path / "x86_64_run"
    _write(d, "pipeline_text_fineweb_minhash_lsh@v1", "daft_ray", "ok", 20, 20, 7.0)
    _write(d, "pipeline_text_fineweb_minhash_lsh@v1", "datajuicer_native", "ok", 20, 20, 6.0)
    _write(d, "pipeline_image_full_min@v2", "daft_ray", "ok", 2, 2, 9.0)

    md = eng.render(eng.collect([str(d)]))
    assert "| pipeline_text_fineweb_minhash_lsh@v1 | implementation_divergent |" in md
    assert "| pipeline_image_full_min@v2 | daft_only |" in md
    assert "MinHash" in md


def test_digest_roundtrip(tmp_path):
    d = tmp_path / "x86_64_perf"
    _write(d, "pipeline_text_fineweb_full_min@v0", "daft_ray", "ok", 20000, 19981, 40.0)
    _write(d, "pipeline_text_fineweb_full_min@v0", "datajuicer_native", "ok", 20000, 19988, 20.0)

    digest = eng.emit_digest([str(d)])
    # 每结果一行,含 task/engine/arch/elapsed
    assert digest.count("\n") == 1  # 2 行 → 1 个换行
    df = tmp_path / "digest_x86.txt"
    df.write_text(digest, encoding="utf-8")

    recs = eng.load_digests([str(df)])
    assert len(recs) == 2
    md = eng.render(recs)
    # digest 里 arch=本机,render 能出表
    assert "pipeline_text_fineweb_full_min@v0" in md


def test_multi_round_takes_fastest(tmp_path):
    d = tmp_path / "x86_64_run"
    _write(d, "t@v0", "daft_ray", "ok", 100, 100, 50.0)
    # 同 task/arch/engine 第二轮更快 → 取 30
    (d / "t@v0__daft_ray__y.json").write_text(json.dumps({
        "task_id": "t@v0", "engine_id": "daft_ray", "status": "ok",
        "metrics": {"input_rows": 100, "output_rows": 100, "elapsed_s": 30.0},
    }), encoding="utf-8")
    recs = eng.collect([str(d)])
    best = eng._fastest_ok(recs, "t@v0", "x86", "daft")
    assert best["elapsed"] == 30.0


def test_input_parity_gate(tmp_path):
    arm = tmp_path / "a_aarch64"; x86 = tmp_path / "a_x86_64"
    # 媒体任务两机 N 不同(真实50 vs 合成2) → 应被对等门标红
    _write(arm, "audio_asr_prep@v0", "daft_ray", "ok", 50, 50, 22.0)
    _write(x86, "audio_asr_prep@v0", "daft_ray", "ok", 2, 2, 7.0)
    # 文本两机一致 20000 → 不报
    _write(arm, "pipeline_text_fineweb_full_min@v0", "daft_ray", "ok", 20000, 19981, 52.0)
    _write(x86, "pipeline_text_fineweb_full_min@v0", "daft_ray", "ok", 20000, 19981, 35.0)
    md = eng.render(eng.collect([str(arm), str(x86)]))
    assert "输入不对等" in md
    # 只取对等违规列表本身(下一个 ## 小节前),避免误捕获后续"Pipeline 语义/公平范围标注"表
    parity_section = md.split("输入不对等")[1].split("\n##")[0]
    assert "audio_asr_prep@v0" in parity_section
    # 文本(两机 N 一致)不应出现在对等违规列表
    assert "pipeline_text_fineweb_full_min" not in parity_section


def test_render_per_op_overhead_split():
    # 媒体小N:算子算力小,固定开销大 → per-op 视图应拆出固定开销行
    recs = [
        {"task": "video_clip_etl@v0", "engine": "daft", "arch": "ARM", "status": "ok",
         "in": 20, "out": 20, "elapsed": 13.0,
         "ops": [{"op": "video_ffmpeg_wrapped_mapper", "s": 6.0, "order": 0}]},
        {"task": "video_clip_etl@v0", "engine": "daft", "arch": "x86", "status": "ok",
         "in": 20, "out": 20, "elapsed": 12.0,
         "ops": [{"op": "video_ffmpeg_wrapped_mapper", "s": 5.0, "order": 0}]},
    ]
    md = eng.render_per_op(recs)
    assert "video_ffmpeg_wrapped_mapper" in md
    assert "固定开销" in md
    # 算子 ARM/x86 = 6/5 = 1.20×
    assert "1.20×" in md
    # 固定开销 = 13-6=7 (ARM), 12-5=7 (x86)
    assert "7.00" in md


def test_render_per_op_no_data():
    recs = [{"task": "t@v0", "engine": "daft", "arch": "ARM", "status": "ok",
             "in": 20, "out": 20, "elapsed": 13.0, "ops": []}]
    md = eng.render_per_op(recs)
    assert "需 materialize_policy=per_op" in md


def _write_bench_bundle(root, arch, elapsed, cycles, instructions, l1_loads, l1_misses, rss):
    d = root / "bench-results" / "20260629_000000" / arch / "daft_ray" / "video_resize_resolution_bench"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({
        "case": "video_resize_resolution_bench",
        "engine": "daft_ray",
        "arch": arch,
        "returncode": 0,
        "status": "ok",
        "elapsed_s": elapsed,
        "input_rows": 20,
        "output_rows": 20,
        "op_boundaries": [{"order": 0, "dj_ops": "video_resize_resolution_mapper",
                           "start_offset_s": 1.0, "end_offset_s": 2.0}],
        "peak_tree_rss_mb": rss,
        "tree_cpu_time_s": {"user": 1.0, "sys": 0.2, "total": 1.2},
    }), encoding="utf-8")
    (d / "perf-stat.txt").write_text(f"""
       100.00 msec task-clock
             7      context-switches
             9      page-faults
       {cycles:,}      cycles
       {instructions:,}      instructions
       {l1_loads:,}      L1-dcache-loads
       {l1_misses:,}      L1-dcache-load-misses
       <not supported>      LLC-loads
       <not supported>      LLC-load-misses
    """, encoding="utf-8")
    return d


def test_bench_summary_render_parses_ipc_cache_rss(tmp_path):
    _write_bench_bundle(tmp_path, "aarch64", 7.2, 2000, 4000, 1000, 50, 512.0)
    _write_bench_bundle(tmp_path, "x86_64", 6.0, 1000, 3000, 2000, 20, 256.0)

    recs = eng.collect_bench_summaries([str(tmp_path / "bench-results")])
    assert len(recs) == 2
    arm = [r for r in recs if r["arch"] == "ARM"][0]
    assert arm["perf"]["ipc"] == 2.0
    assert arm["perf"]["l1d_miss_pct"] == 5.0

    md = eng.render_bench_summaries(recs)
    assert "Bench Capture 跨架构硬件/RSS 对比" in md
    assert "video_resize_resolution_mapper" in md
    assert "1.20×" in md  # elapsed ARM/x86 = 7.2/6.0
    assert "2.00" in md and "3.00" in md  # IPC
    assert "5.00%" in md and "1.00%" in md
    assert "512.00" in md and "256.00" in md


def _write_lock(d, task, engine, elapsed, lock_status, lock_profile="fair_e2e"):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{task}__{engine}__x.json").write_text(json.dumps({
        "task_id": task, "engine_id": engine, "status": "ok",
        "metrics": {"input_rows": 20000, "output_rows": 19900, "elapsed_s": elapsed},
        "perf_lock": {"profile": lock_profile, "status": lock_status,
                      # fail → violations(阻塞);warn → warnings(非阻塞,如 swap_present);pass → 都空
                      "violations": ([{"code": "governor_not_locked"}] if lock_status == "fail" else []),
                      "warnings": ([{"code": "swap_present"}] if lock_status == "warn" else [])},
    }), encoding="utf-8")


def test_perf_lock_routing_excludes_fail_from_fair_table(tmp_path):
    arm = tmp_path / "a_aarch64"; x86 = tmp_path / "a_x86_64"
    _write_lock(arm, "pipeline_text_fineweb_full_min@v0", "daft_ray", 90.0, "pass")
    _write_lock(x86, "pipeline_text_fineweb_full_min@v0", "daft_ray", 60.0, "fail")  # 应被默认排除
    recs = eng.collect([str(arm), str(x86)])

    # 默认:x86 的 fail 结果不进主表(60.00 不出现在 🔒 段之前的主表区)
    md = eng.render(recs)
    main_part = md.split("## 🔒")[0]
    assert "60.00" not in main_part
    assert "90.00" in main_part
    # 🔒 段存在,且列出 fail
    assert "🔒 性能锁状态" in md
    assert "判 fail" in md

    # include_suspicious:fail 结果回到主表
    md2 = eng.render(recs, include_suspicious=True)
    assert "60.00" in md2.split("## 🔒")[0]

    # fair 资格判定
    arm_rec = [r for r in recs if r["arch"] == "ARM"][0]
    x86_rec = [r for r in recs if r["arch"] == "x86"][0]
    assert eng._lock_fair_eligible(arm_rec) is True
    assert eng._lock_invalid(x86_rec) is True


def test_perf_lock_warn_is_fair_eligible_but_still_disclosed(tmp_path):
    arm = tmp_path / "a_aarch64"; x86 = tmp_path / "a_x86_64"
    _write_lock(arm, "audio_asr_prep@v0", "datajuicer_native", 15.69, "warn")
    _write_lock(x86, "audio_asr_prep@v0", "datajuicer_native", 9.86, "pass")
    recs = eng.collect([str(arm), str(x86)])

    md = eng.render(recs)
    main_part = md.split("## 🔒")[0]
    # warn 的 ARM 数值照常进主表(只有 fail 才排除)
    assert "15.69" in main_part
    assert "9.86" in main_part
    # 🔒 段标黄,且如实披露 warn 原因(swap_present),不假装无事
    assert "🟡 warn" in md
    assert "swap_present" in md

    arm_rec = [r for r in recs if r["arch"] == "ARM"][0]
    assert eng._lock_fair_eligible(arm_rec) is True   # warn 仍合格
    assert eng._lock_invalid(arm_rec) is False         # warn 不是 invalid


def _stat_rec(case, engine, arch, elapsed, lock_status="pass", ipc=1.5, rss=100.0, cpu=2.0,
              profile="fair_e2e"):
    lock = None if profile is None else {
        "profile": profile, "status": lock_status, "violations": [],
        "warnings": ([{"code": "swap_present"}] if lock_status == "warn" else [])}
    return {
        "case": case, "engine": engine, "arch": arch, "status": "ok", "returncode": 0,
        "elapsed": elapsed, "in": 100, "out": 100, "peak_rss": rss, "tree_cpu_total": cpu,
        "perf_lock": lock,
        "perf": {"ipc": ipc, "l1d_miss_pct": 1.0, "llc_miss_pct": 2.0},
        "op_boundaries": [], "ops": [],
    }


def test_bench_stats_profile_filter_isolates_fair_e2e():
    # 同一 case 混了 fair_e2e / smoke / 无锁(attribution 旧跑) 三种 profile
    recs = [
        _stat_rec("t@v0", "daft", "x86", 100.0, "pass", profile="fair_e2e"),
        _stat_rec("t@v0", "daft", "x86", 102.0, "pass", profile="fair_e2e"),
        _stat_rec("t@v0", "daft", "x86", 9.0, "pass", profile="smoke"),       # 不该进 fair 表
        _stat_rec("t@v0", "daft", "x86", 999.0, "pass", profile=None),         # 无锁旧跑,不该进
    ]
    # 不过滤:三 profile 全聚合 → rounds=4(无锁的 None 也算 ok)
    md_all = eng.render_bench_stats(recs)
    line_all = [l for l in md_all.splitlines() if "| t@v0 |" in l and "| daft | x86 |" in l][0]
    assert "| 4 |" in line_all
    assert "全 profile 混合" in md_all

    # --profile fair_e2e:只剩 2 轮,median=101,smoke 的 9.0 / 无锁 999 都被剔除
    md_fair = eng.render_bench_stats(recs, profile="fair_e2e")
    line_fair = [l for l in md_fair.splitlines() if "| t@v0 |" in l and "| daft | x86 |" in l][0]
    assert "| 2 |" in line_fair
    assert "101.00" in line_fair
    assert "profile=fair_e2e" in md_fair
    assert len(eng._bench_rounds(recs, "t@v0", "daft", "x86", profile="fair_e2e")) == 2


def test_bench_stats_multiround_median_cv_and_fail_excluded():
    recs = [
        _stat_rec("t@v0", "daft", "ARM", 10.0, "warn"),
        _stat_rec("t@v0", "daft", "ARM", 12.0, "warn"),
        _stat_rec("t@v0", "daft", "ARM", 14.0, "warn"),   # median=12, min=10, max=14
        _stat_rec("t@v0", "daft", "x86", 6.0, "pass"),
        _stat_rec("t@v0", "daft", "x86", 8.0, "pass"),     # median=7
    ]
    # 一条 fail 轮:必须被排除,不污染 median/rounds
    bad = _stat_rec("t@v0", "daft", "ARM", 1.0, "pass")
    bad["perf_lock"]["status"] = "fail"
    bad["perf_lock"]["violations"] = [{"code": "governor_not_locked"}]
    recs.append(bad)

    md = eng.render_bench_stats(recs)
    # ARM 聚合 3 轮(fail 的第 4 轮被排除),median=12.00 / min=10.00 / max=14.00
    assert "多轮稳定性" in md
    arm_line = [l for l in md.splitlines() if "| t@v0 |" in l and "| daft | ARM |" in l][0]
    assert "| 3 |" in arm_line          # rounds=3,不是 4
    assert "10.00" in arm_line and "12.00" in arm_line and "14.00" in arm_line
    assert "fair_e2e/warn/swap_present" in arm_line
    # fail 轮(elapsed=1.0)被排除:rounds=3 且 min=10.00(非 1.00)已证明
    assert arm_line.split("| 3 |")[1].lstrip().startswith("10.00")
    # 中位数跨架构比值 ARM/x86 = 12/7 = 1.71×
    assert "1.71×" in md
    # warn 仍被聚合(不是 fail)→ ARM 有数据
    arm_rounds = [r for r in recs if r["arch"] == "ARM" and r["perf_lock"]["status"] == "warn"]
    assert len(eng._bench_rounds(recs, "t@v0", "daft", "ARM")) == len(arm_rounds)


def test_bench_digest_roundtrip_cross_host(tmp_path):
    arm_dir = _write_bench_bundle(tmp_path / "arm_host", "aarch64", 7.2, 2000, 4000, 1000, 50, 512.0)
    x86_dir = _write_bench_bundle(tmp_path / "x86_host", "x86_64", 6.0, 1000, 3000, 2000, 20, 256.0)

    arm_digest = tmp_path / "arm.digest.jsonl"
    x86_digest = tmp_path / "x86.digest.jsonl"
    arm_digest.write_text(eng.emit_bench_digest([str(arm_dir)]), encoding="utf-8")
    x86_digest.write_text(eng.emit_bench_digest([str(x86_dir)]), encoding="utf-8")

    recs = eng.load_bench_digests([str(arm_digest), str(x86_digest)])
    assert {r["arch"] for r in recs} == {"ARM", "x86"}
    md = eng.render_bench_summaries(recs)
    assert "| video_resize_resolution_bench | daft |" in md
    assert "7.20" in md and "6.00" in md
    assert "1.20×" in md
