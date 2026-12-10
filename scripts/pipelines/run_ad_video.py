#!/usr/bin/env python3
"""AD 视频处理 pipeline（pipeline_ad_video）一键入口：rosbag → H.265 码流及 offset → Lance → 拼请求 → 读 GOP
→ 解码（PyAV 对照 B2 / Lance 动态库引擎 E）→ 张量。

依次跑入湖（run_ad_video_ingest.py）和每种请求形状的取帧（run_ad_video_gop_dataloader.py），再写本 pipeline 的结果。
入湖只需一次：已有冻结产物时用 --reuse-ingest 跳过，取帧仍会复核冻结输入，不符直接失败。各段分别计时、分别报告，不相加；
当前分析范围只看视频处理（取帧），构建与入湖照常计时、单独报告。

本脚本用开源 Lance 环境的 python 启动，跑入湖和 PyAV 路线；E 用 --media-python 指定的 fork 环境跑，
media-reference 表和构建记录在计时外生成，也可用 --reuse-media 复用。

    python scripts/pipelines/run_ad_video.py --tier s10 --tables-dir <nusc_tables/v1.0-mini> --out-dir $OUT \\
        --media-python <xmedia/bin/python> --media-fork-root <lance fork> --result-json $OUT/ad_video_result.json
    python scripts/validation/check_golden_acceptance.py --core-set deep_extension --pipeline-id pipeline_ad_video \\
        --result-json $OUT/ad_video_result.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


ENGINE_LIB = "target/release/liblance_media_ffmpeg_engine.so"
IMPORTER = "target/release/lance-ffmpeg-import"
MEDIA_TABLE = "ad_video_media.lance"
MEDIA_MANIFEST = "media_reference_manifest.json"
MEDIA_RECORD = "media_fork_build_record.json"


def _run(name: str, argv: list[str], log: Path, env: dict[str, str], python: str | None = None) -> bool:
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.run([python or sys.executable, *argv], cwd=_REPO_ROOT, env=env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    print(f"[ad-video] {name} rc={rc}（{log}）", flush=True)
    return rc == 0


def _check_reused_media(media_dir: Path, frozen: dict) -> None:
    """复用的媒体表必须是这次入湖建的；E 的像素虽会与 oracle 比对，这里先在启动取帧前挡掉。"""
    manifest = json.loads((media_dir / MEDIA_MANIFEST).read_text(encoding="utf-8"))
    wrong = [k for k in ("frames_uri", "streams_uri", "frames_version", "streams_version")
             if str(manifest.get(k)) != str(frozen.get(k))]
    if wrong:
        raise ValueError(f"--reuse-media 不是这次入湖的产物，不一致：{wrong}")
    missing = [n for n in (MEDIA_TABLE, MEDIA_RECORD) if not (media_dir / n).exists()]
    if missing:
        raise ValueError(f"--reuse-media 缺 {missing}")


def _prepare_media(args, frozen: dict, out: Path, env: dict[str, str]) -> Path | None:
    """计时外生成 E 的 media-reference 表和构建记录，返回所在目录；失败返回 None。"""
    media_dir = out / "media_ref"
    media_dir.mkdir(parents=True, exist_ok=True)
    fork = Path(args.media_fork_root)
    from registry import resolve_impl
    import_step = Path(resolve_impl("ad_video_media_reference_import", "ad_stage")[0])
    tool_dir = Path(getattr(args, "media_tools_dir", None) or (_REPO_ROOT / import_step.parent))
    importer_script = tool_dir / import_step.name
    record_script = tool_dir / "capture_ad_video_media_build_record.py"
    for script in (importer_script, record_script):
        if not script.is_file():
            raise FileNotFoundError(f"engine comparison needs {script}; supply --media-tools-dir with the matching tools")
    argv = [str(importer_script.resolve()), "--frames-uri", frozen["frames_uri"],
            "--streams-uri", frozen["streams_uri"], "--out-dir", str(media_dir), "--fork-root", str(fork),
            "--importer", args.media_importer or str(fork / IMPORTER)]
    if not _run("媒体表", argv, out / "media_ref.log", env, python=args.media_python):
        return None
    argv = [str(record_script.resolve()), "--fork-root", str(fork),
            "--engine-path", args.media_engine_path or str(fork / ENGINE_LIB), "--out", str(media_dir / MEDIA_RECORD)]
    if not _run("构建记录", argv, out / "media_build_record.log", env, python=args.media_python):
        return None
    return media_dir


def _build_bags(args, out: Path, env: dict[str, str]) -> dict | None:
    """构建段（单独计时）：原始 nuScenes 相机图片 + 元数据 → libx265 H.265（冻结编码参数）→ ROS1 bag。

    产物写到本次运行目录（不覆盖已冻结的 fixtures）；rollup 与 configs/ad_video_tiers.json 的冻结值对照记录，
    入湖的 bag_rollup_current 门照常要求一致（编码器跨架构不保证同字节，不一致如实报告，不绕过）。
    """
    from scripts.pipelines.run_ad_video_ingest import _resolve_tables_dir
    build_root = out / "build"
    from registry import resolve_impl
    argv = [resolve_impl("nusc_h265_rosbag_build", "ad_stage")[0], "--tables-dir", str(_resolve_tables_dir(args.tables_dir)),
            "--nusc-root", args.build_nusc_root, "--tier", args.tier, "--out", str(build_root),
            "--workers", str(args.build_workers)]
    if getattr(args, "video_profile", "rgb24") != "rgb24":
        argv += ["--video-profile", args.video_profile]
    if os.environ.get("VOLC_PRIMARY_EXECUTION"):
        primary = json.loads(os.environ["VOLC_PRIMARY_EXECUTION"])
        argv += ["--use-ray", "--ray-num-cpus", str(primary["ray_cpus"])]
    elif getattr(args, "ray_build", False):
        argv += ["--use-ray", "--ray-num-cpus", str(args.ray_num_cpus)]
    t0 = time.perf_counter()
    ok = _run("构建", argv, out / "build.log", env)
    build_s = time.perf_counter() - t0
    if not ok:
        return None
    manifest = json.loads((build_root / args.tier / "bag_manifest.json").read_text(encoding="utf-8"))
    from runner import ad_video_chain   # 与入湖 bag_rollup_current 门读同一份冻结配置
    tiers = json.loads(Path(ad_video_chain.DEFAULT_TIERS_CONFIG).read_text(encoding="utf-8"))
    frozen = ((tiers.get("tiers") or {}).get(args.tier) or {}).get("bag_rollup_sha256")
    record = {"stage": "build", "build_s": round(build_s, 3), "encode_seconds": manifest.get("encode_seconds"),
              "bag_root": str(build_root), "bag_manifest": str(build_root / args.tier / "bag_manifest.json"),
              "bag_rollup_sha256": manifest.get("bag_rollup_sha256"), "frozen_bag_rollup_sha256": frozen,
              "matches_frozen": bool(frozen) and manifest.get("bag_rollup_sha256") == frozen,
              "n_bags": len(manifest.get("bags") or []), "n_frames": manifest.get("n_frames"),
              "n_key_frames": manifest.get("n_key_frames"), "encoder": manifest.get("encoder"),
              "tools": manifest.get("tools"), "workers": args.build_workers}
    (out / "build_result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def main() -> int:
    if any(arg == "--task" or arg.startswith("--task=") for arg in sys.argv[1:]):
        from runner.ad_video_launch import main as launch_main
        return launch_main()
    ap = argparse.ArgumentParser(description="AD 视频处理 pipeline 一键入口（构建 + 入湖 + 取帧）")
    ap.add_argument("--tier", required=True, help="configs/ad_video_tiers.json 的分档")
    ap.add_argument("--tables-dir", default=None)
    ap.add_argument("--bag-root", default=None, help="build_nusc_h265_rosbag 产物根")
    ap.add_argument("--build-nusc-root", default=None,
                    help="给出则先跑构建段（单独计时）：从该 nuScenes 原始数据根（samples/ sweeps/）生成本次运行的 bag，"
                         "再用这批 bag 入湖；与 --bag-root / --reuse-ingest 互斥")
    ap.add_argument("--build-workers", type=int, default=6, help="构建段并行编码进程数")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reuse-ingest", default=None, help="已有入湖的 --result-json；给出则跳过入湖")
    ap.add_argument("--shapes", default="r1,r2g", help="请求形状；r1=nuScenes 原生历史，r2g=接近 AD GOP 复用的合成形状")
    ap.add_argument("--paths", default="b2,e", help="解码路线；默认 B2（PyAV 对照）和 E（Lance 动态库引擎），B1 可加入作诊断")
    ap.add_argument("--media-python", default=None, help="E 的 fork 环境 python；--paths 含 e 时必需")
    ap.add_argument("--media-fork-root", default=None, help="Lance fork 仓库根；--paths 含 e 时必需")
    ap.add_argument("--media-engine-path", default=None, help=f"引擎动态库；默认 <fork>/{ENGINE_LIB}")
    ap.add_argument("--media-importer", default=None, help=f"media-reference importer；默认 <fork>/{IMPORTER}")
    ap.add_argument("--reuse-media", default=None, help="已有的媒体目录（上次运行的 <out-dir>/media_ref）；给出则不重建")
    ap.add_argument("--batch-limit", type=int, default=0, help="0 = 不限；非零仅作诊断，父级 formal=false")
    ap.add_argument("--batch-stride", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--use-ray", action="store_true",
                    help="正式运行必须加：入湖与取帧都在 Ray 上执行。不加为本地执行器调试模式，结果不是 formal")
    ap.add_argument("--ray-num-cpus", type=int, default=None)
    ap.add_argument("--partitions", type=int, default=1, help="取帧的 Ray 分区数")
    ap.add_argument("--udf-concurrency", type=int, default=1)
    ap.add_argument("--batches-per-query", type=int, default=1,
                    help="每个 Daft 查询窗口的 batch 数；1 = 逐批查询（每窗口重建 UDF）。窗口内解码结果会收集到主进程，调大须关注内存")
    ap.add_argument("--worker-tensor-size", default=None,
                    help="两条路线共用的公共缩放 + worker 内张量组装，如 1280x704（普通相机）；不给 = 原分辨率、driver 组装")
    ap.add_argument("--cache-state", choices=("cold", "warm", "unknown"), default="unknown")
    ap.add_argument("--result-json", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # shell 里泄漏的 UDF 并发旋钮会改写执行计划（曾挤爆 actor 启动），一律清掉
    env.pop("VOLC_UDF_CONCURRENCY", None)
    env.pop("VOLC_UDF_USE_PROCESS", None)
    if not args.use_ray:
        print("[ad-video] 本地执行器调试模式：结果 formal=false，不能作为验收或性能结果；正式运行加 --use-ray", flush=True)
    ray = ["--use-ray"] if args.use_ray else []
    if args.use_ray and args.ray_num_cpus:
        ray += ["--ray-num-cpus", str(args.ray_num_cpus)]
    shapes = [s for s in args.shapes.split(",") if s]
    paths = [p for p in args.paths.split(",") if p]
    b_paths = [p for p in paths if p != "e"]
    with_engine = "e" in paths
    if with_engine and not (args.media_python and args.media_fork_root):
        ap.error("--paths 含 e 时必须给 --media-python 和 --media-fork-root")
    env_e = {**env, "LD_LIBRARY_PATH": str(Path(args.media_python).parent.parent / "lib")} if with_engine else env

    if args.build_nusc_root and (args.bag_root or args.reuse_ingest):
        ap.error("--build-nusc-root 与 --bag-root / --reuse-ingest 互斥")
    build = None
    if args.build_nusc_root:
        build = _build_bags(args, out, env)
        if build is None:
            return 1
        args.bag_root = build["bag_root"]
    ingest_result = Path(args.reuse_ingest) if args.reuse_ingest else out / "ingest_result.json"
    if not args.reuse_ingest:
        argv = ["scripts/pipelines/run_ad_video_ingest.py", "--tier", args.tier, "--out-dir", str(out / "ingest"),
                "--result-json", str(ingest_result), "--metrics-json", str(out / "ingest_metrics.json"),
                "--cache-state", args.cache_state, *ray]
        argv += ["--tables-dir", args.tables_dir] if args.tables_dir else []
        argv += ["--bag-root", args.bag_root] if args.bag_root else []
        if not _run("入湖", argv, out / "ingest.log", env):
            return 1
    from runner.ad_video_chain import validate_ingest_for_tier
    from runner.ad_video_gop_dataloader import load_ingest_result
    ingest = load_ingest_result(ingest_result)
    try:
        validate_ingest_for_tier(ingest, args.tier)
    except ValueError as exc:
        ap.error(str(exc))
    frozen = ingest["frozen_output"]

    media_dir: Path | None = None
    if with_engine:
        if args.reuse_media:
            media_dir = Path(args.reuse_media)
            try:
                _check_reused_media(media_dir, frozen)
            except (OSError, ValueError) as exc:
                ap.error(str(exc))
        else:
            media_dir = _prepare_media(args, frozen, out, env_e)
            if media_dir is None:
                return 1

    results: dict[str, Path] = {}
    ok = True
    routes = [("pyav", b_paths, None, env, [])] if b_paths else []
    if with_engine:
        record = media_dir / MEDIA_RECORD
        engine = args.media_engine_path or json.loads(record.read_text(encoding="utf-8"))["engine_path"]
        routes.append(("engine", ["e"], args.media_python, env_e,
                       ["--media-uri", str(media_dir / MEDIA_TABLE), "--media-engine-path", engine,
                        "--media-build-record", str(record)]))
    for shape in shapes:
        for route, route_paths, python, route_env, extra in routes:
            name = f"{shape}_{route}"
            result = out / f"dataloader_{name}_result.json"
            argv = ["scripts/pipelines/run_ad_video_gop_dataloader.py", "--frames-uri", frozen["frames_uri"],
                    "--streams-uri", frozen["streams_uri"], "--ingest-result", str(ingest_result), "--shape", shape,
                    "--paths", ",".join(route_paths), "--batch-limit", str(args.batch_limit),
                    "--batch-stride", str(args.batch_stride), "--rounds", str(args.rounds),
                    "--partitions", str(args.partitions), "--udf-concurrency", str(args.udf_concurrency),
                    "--batches-per-query", str(args.batches_per_query), *ray, *extra,
                    *(["--worker-tensor-size", args.worker_tensor_size] if args.worker_tensor_size else []),
                    "--out-dir", str(out / f"dataloader_{name}"), "--result-json", str(result),
                    "--metrics-json", str(out / f"dataloader_{name}_metrics.json")]
            if _run(f"取帧 {shape} {route}", argv, out / f"dataloader_{name}.log", route_env, python=python):
                results[f"{shape}/{route}"] = result
            else:
                ok = False

    from runner.ad_video_chain import PIPELINE_ID, build_chain_result
    media = {"media_dir": str(media_dir), "media_uri": str(media_dir / MEDIA_TABLE),
             "build_record": str(media_dir / MEDIA_RECORD)} if media_dir else None
    chain = build_chain_result(ingest_result, results, required_shapes=shapes, required_paths=paths, media=media)
    chain["build"] = build   # 构建段单独计时、单独报告，不与入湖、取帧相加；None = 本次未跑构建段（用已冻结 bag）
    Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.result_json).write_text(json.dumps({PIPELINE_ID: chain}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: chain[k] for k in ("status", "formal", "formal_blockers", "scope", "gates")},
                     ensure_ascii=False, indent=2))
    if not args.use_ray:
        # 本地执行器调试：执行成功即 rc=0，正式资格另由 formal / formal_blockers 给出（恒为非 formal）
        print(f"[ad-video] 本地执行器调试运行 status={chain['status']} formal={chain['formal']}", flush=True)
        return 0 if ok and chain["status"] == "ok" else 1
    return 0 if ok and chain["formal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
