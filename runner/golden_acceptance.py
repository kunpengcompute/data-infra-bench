"""Golden acceptance 校验（设计裁定 2026-07-03 裁定③ + 第三批口径）：core pipeline 产物
按**业务产物**验收，不按 output_rows>0 蒙混。

通用 gate：校验规则(contract)放 `configs/golden_acceptance.json`，本模块只做通用判定，
不硬编码单条 pipeline 业务细节。`check_golden(contract, result)` 是**纯函数**（不依赖
daft/lance），result 由 CLI 从真实 Lance/run 提取或测试注入。

contract 字段（每条 core pipeline 一份）：
  required_columns        : 必须存在的列
  vector_columns          : {列: 维度}——须 fixed_size_list<float>[维度]（ANN-ready）
  parent_link_checks      : 两层派生表 parent_id 不断链的检查名
  allow_empty             : 是否允许空输出（否则 output_rows<=0 fail）
  expected_filter_effect  : "has_kept_and_dropped"（含 filter 的 core 须有保留+剔除样本）| "none"
  required_fingerprints   : 必须存在且一致的指纹（input_fingerprint/checksum_rollup/spec_fingerprint…）
  lance_outputs           : 必须可回读的 Lance 产物路径
  json_columns            : {列: {required_keys:[...], enums:{字段:[允许值]}}}——列内 JSON 字符串的
                            业务 schema：必需键须在**所有行**存在、枚举字段取值须合法（如 ad_index_json）
  fixture_bundle          : 仓库内冻结记录路径（configs/fixture_freeze/*.json）——整套输入文件按记录重算并
                            逐项比对，run manifest 须带已验证且相同的 bundle 哈希
  id_expectations         : {expected: 期望文件, manifest: fixture manifest, id_field: 冻结源文档 ID 列}
                            ——先校验期望文件 sha256 与 manifest 一致，再按 ID 与主产物逐条核对

result 字段（实测描述）：
  status(str) / output_rows(int) / columns({列:类型}) / lance_readable(bool) /
  fingerprints_ok({指纹:bool}) / vector_columns({列:{dim,is_fixed_size_list}}) /
  filter_kept(int) / filter_dropped(int) / parent_link_ok({检查:bool}) /
  json_columns({列:{readable,parse_ok,common_keys,enum_values}})
"""
from __future__ import annotations

from typing import Any, Mapping


def check_golden(contract: Mapping[str, Any], result: Mapping[str, Any]) -> list[str]:
    """按 golden contract 校验一条 core pipeline 的实测 result，返回违规列表（空=通过）。

    设计 fail 条件：status!=ok / 空输出无业务理由 / schema 漂移(缺列) / vector 维度错 /
    fingerprint 不一致 / parent_id 断链 / 含 filter 却无保留或剔除样本 / Lance 不可回读。
    """
    errors: list[str] = []
    pid = contract.get("pipeline_id", "?")

    # 1. status
    if result.get("status") != "ok":
        errors.append(f"[{pid}] status != ok: {result.get('status')!r}")

    # 2. output_rows（除非 allow_empty）
    rows = result.get("output_rows")
    if not contract.get("allow_empty", False):
        if not isinstance(rows, (int, float)) or rows <= 0:
            errors.append(f"[{pid}] output_rows 非正且未 allow_empty: {rows!r}")

    # 3. required columns（schema 完整/不漂移）
    cols = result.get("columns") or {}
    for c in contract.get("required_columns", []):
        if c not in cols:
            errors.append(f"[{pid}] 缺 required column: {c}")

    # 4. vector 列维度（fixed_size_list<float>[dim]）
    res_vec = result.get("vector_columns") or {}
    for col, want_dim in (contract.get("vector_columns") or {}).items():
        info = res_vec.get(col)
        if not info:
            errors.append(f"[{pid}] 缺 vector column: {col}")
            continue
        if not info.get("is_fixed_size_list"):
            errors.append(f"[{pid}] vector column {col} 非 fixed_size_list（ANN 不可用）")
        if int(info.get("dim", -1)) != int(want_dim):
            errors.append(f"[{pid}] vector column {col} 维度 {info.get('dim')} != 声明 {want_dim}")

    # 5. fingerprint 一致
    fp_ok = result.get("fingerprints_ok") or {}
    for fp in contract.get("required_fingerprints", []):
        if not fp_ok.get(fp):
            errors.append(f"[{pid}] fingerprint 不一致/缺失: {fp}")

    # 6. parent_id 不断链（两层派生表）
    link_ok = result.get("parent_link_ok") or {}
    for chk in contract.get("parent_link_checks", []):
        if not link_ok.get(chk):
            errors.append(f"[{pid}] parent_id 断链: {chk}")

    # 7. filter 语义（含 filter 的 core 须有保留 + 剔除样本）
    if contract.get("expected_filter_effect") == "has_kept_and_dropped":
        kept = result.get("filter_kept", 0)
        dropped = result.get("filter_dropped", 0)
        if not (kept and kept > 0):
            errors.append(f"[{pid}] filter 无保留样本（kept={kept}）")
        if not (dropped and dropped > 0):
            errors.append(f"[{pid}] filter 无剔除样本（dropped={dropped}）")

    # 8. Lance 产物可回读
    if contract.get("lance_outputs") and not result.get("lance_readable", False):
        errors.append(f"[{pid}] Lance 产物不可回读")

    # 9. JSON 字符串列 schema（如 ad_index_json）：必需键须在所有行都存在 + 枚举值合法
    res_json = result.get("json_columns") or {}
    for jcol, spec in (contract.get("json_columns") or {}).items():
        obs = res_json.get(jcol) or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] json 列 {jcol} 不可回读")
            continue
        if not obs.get("parse_ok", True):
            errors.append(f"[{pid}] json 列 {jcol} 存在无法解析为 dict 的行")
        common = set(obs.get("common_keys") or [])
        for k in spec.get("required_keys", []):
            if k not in common:
                errors.append(f"[{pid}] json 列 {jcol} 缺必需键(非所有行都含): {k}")
        for field, allowed in (spec.get("enums") or {}).items():
            seen = set(obs.get("enum_values", {}).get(field, []))
            bad = seen - {str(a) for a in allowed}
            if bad:
                errors.append(f"[{pid}] json 列 {jcol}.{field} 非法枚举值: {sorted(bad)}")

    # 9a. fixture bundle 冻结：仓库记录必须存在，整套输入与之逐项一致，且本次运行用的就是它
    if contract.get("fixture_bundle"):
        obs = result.get("fixture_bundle") or {}
        if not obs.get("ok"):
            errors.append(f"[{pid}] fixture bundle 未通过冻结校验: {obs.get('errors') or '缺 fixture_bundle 观测'}")

    # 9b. 按冻结源文档 ID 核对去重期望：应保留的都在、应删除的都不在、没有未知 ID
    if contract.get("id_expectations"):
        obs = result.get("id_expectation") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] 无法按 ID 核对期望: {obs.get('error', '缺 id_expectation 观测')}")
        elif not obs.get("ok"):
            errors.append(
                f"[{pid}] 去重结果与按 ID 期望不符: 缺应保留 {obs.get('missing_expected_kept')} / "
                f"保留了应删除 {obs.get('kept_but_expected_dropped')} / 未知 ID {obs.get('unknown_ids')}"
                f"（期望保留 {obs.get('expected_kept')}，实际保留 {obs.get('observed_kept')}；样例 {obs.get('samples')}）")

    # 10. 派生代表帧(P-3 C1)：三表集合守恒 + 一段一帧 + payload 非空 + 列齐 + 失败码合法 + 父键不断链
    dfspec = contract.get("derived_frame")
    if dfspec:
        obs = result.get("derived_frame") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] derived_frame 三表不可回读(segments/frames/frame_failures)")
        else:
            if dfspec.get("conservation_by_segment_id") and not obs.get("conservation_by_segment_id"):
                errors.append(
                    f"[{pid}] segment_id 集合守恒破坏(每段须恰好落成功帧或失败之一;"
                    f"frames_unique={obs.get('frames_unique')} failures_unique={obs.get('failures_unique')} "
                    f"disjoint={obs.get('frame_fail_disjoint')} covers_all={obs.get('covers_all_segments')})")
            if dfspec.get("one_frame_per_valid_segment") and not obs.get("one_frame_per_valid_segment"):
                errors.append(f"[{pid}] 非一段一帧(frames.parent_id 重复或有孤儿)")
            # 至少一段成功抽帧(健康 fixture;防整批解码失败仍被守恒放行。损坏视频专项测可关此项)
            if dfspec.get("require_success_frame") and not (int(obs.get("n_frames") or 0) > 0):
                errors.append(f"[{pid}] 无任何成功帧(require_success_frame;整批抽帧失败?)")
            if dfspec.get("payload_column") and not obs.get("payload_nonempty"):
                errors.append(f"[{pid}] 帧 payload 列 {dfspec['payload_column']} 存在空/缺")
            # payload 须为二进制 JPEG 列(非空字符串列不算)
            if dfspec.get("payload_binary") and not obs.get("payload_binary_ok"):
                errors.append(f"[{pid}] 帧 payload 列 {dfspec.get('payload_column')} 非二进制(binary/large_binary)")
            for c in dfspec.get("required_frame_columns", []):
                if c not in (obs.get("frame_columns") or []):
                    errors.append(f"[{pid}] video_frames 缺列: {c}")
            for c in dfspec.get("required_failure_columns", []):
                if c not in (obs.get("failure_columns") or []):
                    errors.append(f"[{pid}] video_frame_failures 缺列: {c}")
            allowed = set(dfspec.get("allowed_failure_codes") or [])
            if allowed:
                bad = set(obs.get("failure_codes") or []) - allowed
                if bad:
                    errors.append(f"[{pid}] 非法失败码: {sorted(bad)}")
            if dfspec.get("frame_parent_link") and not obs.get("frame_parent_link_ok"):
                errors.append(f"[{pid}] 帧父键断链: {dfspec['frame_parent_link']}")

    # 11. PDF 深度合同(T0+T1)：5 表列齐 + 枚举受限 + text_source 规则 + 守恒 + chunk↔block 溯源
    if contract.get("pages_output"):
        obs = result.get("pdf_deep") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] pdf_deep 5 表不可回读(media_objects/pdf_pages/pdf_blocks/pdf_chunks/pdf_failures)")
        else:
            _col_map = [
                ("required_document_columns", "document_columns", "media_objects"),
                ("required_page_columns", "page_columns", "pdf_pages"),
                ("required_block_columns", "block_columns", "pdf_blocks"),
                ("required_table_columns", "table_columns", "pdf_tables"),
                ("required_chunk_columns", "chunk_columns", "pdf_chunks"),
                ("required_failure_columns", "failure_columns", "pdf_failures"),
            ]
            for ckey, okey, tname in _col_map:
                have = set(obs.get(okey) or [])
                for c in contract.get(ckey, []):
                    if c not in have:
                        errors.append(f"[{pid}] {tname} 缺列: {c}")
            _enum_map = [
                ("text_source_enum", "text_source_values", "text_source"),
                ("ocr_status_enum", "ocr_status_values", "ocr_status"),
                ("document_status_enum", "document_status_values", "document_status"),
                ("failure_scope_enum", "failure_scope_values", "failure.scope"),
                ("allowed_failure_codes", "failure_codes", "failure_code"),
            ]
            for ckey, okey, label in _enum_map:
                allowed = contract.get(ckey)
                if allowed is not None:
                    bad = set(obs.get(okey) or []) - {str(a) for a in allowed}
                    if bad:
                        errors.append(f"[{pid}] {label} 非法枚举值: {sorted(bad)}")
            rules = contract.get("text_source_rules") or {}
            if rules.get("ocr_pages_require_nonempty_char_count") and not obs.get("ocr_pages_char_ok"):
                errors.append(f"[{pid}] 存在 text_source=ocr 但 char_count<=0 的页")
            if rules.get("none_pages_emit_no_chunk") and not obs.get("none_pages_no_block_ok"):
                errors.append(f"[{pid}] text_source=none 的页仍产块/chunk(应零 chunk)")
            if rules.get("none_pages_emit_exactly_one_failure") and not obs.get("none_pages_one_failure_ok"):
                errors.append(f"[{pid}] text_source=none 的页未恰有一条 no_text_extractable 失败")
            cons = contract.get("conservation") or {}
            if cons.get("every_opened_page_one_row") and not obs.get("pages_unique"):
                errors.append(f"[{pid}] page_id 不唯一(页守恒破坏)")
            if cons.get("document_open_failure_zero_pages") and not obs.get("doc_open_failure_zero_pages_ok"):
                errors.append(f"[{pid}] 文档级失败的文档仍有页(应零页)")
            if cons.get("chunk_block_provenance") and not obs.get("chunk_block_provenance_ok"):
                errors.append(f"[{pid}] chunk.source_block_ids 存在不指向 pdf_blocks 的孤儿 id")
            # T2：cells_json 可解析（保 null，不扁平/空串伪造）
            if contract.get("tables_output"):
                if obs.get("cells_json_parse_ok") is False:
                    errors.append(f"[{pid}] pdf_tables.cells_json 存在无法解析的行")
                if obs.get("tables_parent_link_ok") is False:
                    errors.append(f"[{pid}] pdf_tables.parent_id 存在不指向 pdf_pages 的孤儿 page_id")

    # 12. AD 深度合同(C3)：7 表列齐 + 守恒(object XOR frame/failure) + 自然键唯一 + 枚举 + JSON 可解析
    if contract.get("frames_output"):
        obs = result.get("ad_deep") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] ad_deep 7 表不可回读(media_objects/ad_samples/ad_sensor_frames/"
                          f"ad_sensors/ad_calibrations/ad_ego_poses/ad_failures)")
        else:
            _cmap = [
                ("required_object_columns", "objects_columns", "media_objects"),
                ("required_sample_columns", "samples_columns", "ad_samples"),
                ("required_frame_columns", "frames_columns", "ad_sensor_frames"),
                ("required_sensor_columns", "sensors_columns", "ad_sensors"),
                ("required_calibration_columns", "calibrations_columns", "ad_calibrations"),
                ("required_ego_pose_columns", "ego_poses_columns", "ad_ego_poses"),
                ("required_failure_columns", "failures_columns", "ad_failures"),
            ]
            for ckey, okey, tname in _cmap:
                have = set(obs.get(okey) or [])
                for c in contract.get(ckey, []):
                    if c not in have:
                        errors.append(f"[{pid}] {tname} 缺列: {c}")
            _emap = [
                ("channel_enum", "channel_values", "channel"),
                ("modality_enum", "modality_values", "modality"),
                ("failure_code_enum", "failure_codes", "failure_code"),
                ("failure_scope_enum", "failure_scopes", "failure.scope"),
            ]
            for ckey, okey, label in _emap:
                allowed = contract.get(ckey)
                if allowed is not None:
                    bad = set(obs.get(okey) or []) - {str(a) for a in allowed}
                    if bad:
                        errors.append(f"[{pid}] {label} 非法枚举值: {sorted(bad)}")
            cons = contract.get("conservation") or {}
            if cons.get("object_frame_xor_failure") and not obs.get("object_frame_xor_failure_ok"):
                errors.append(f"[{pid}] 输入守恒破坏(每 object 须恰 frame 或 failure 之一,不重不漏)")
            if contract.get("natural_key_unique") and not obs.get("natural_key_unique_ok"):
                errors.append(f"[{pid}] 自然键在维表内不唯一: {obs.get('natural_key_unique_detail')}")
            if contract.get("json_structure_columns") and not obs.get("json_structure_parse_ok"):
                errors.append(f"[{pid}] 存在无法解析的 JSON 结构列(calibration/ego_pose)")

    # 13. AD hardcase（A–I）：输入冻结 + 各阶段表列齐/枚举 + B 唯一键 + D 守恒 + E 六路投影/点云覆盖
    #     + 点云读失败路由 + F 候选 == 按规则重算 + G 趋势/事件 + I 回归集 + H/I 模型链（完整链时）
    if contract.get("hardcase_output"):
        obs = result.get("ad_hardcase") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] ad_hardcase 阶段表不可回读")
        else:
            have_cols = obs.get("columns") or {}
            req_cols = dict(contract.get("hardcase_required_columns") or {})
            if obs.get("model_chain"):
                req_cols.update(contract.get("hardcase_model_required_columns") or {})
            elif contract.get("require_model_chain"):
                errors.append(f"[{pid}] 本次是 --no-model 基线(无 H 描述/Embedding、无 I 向量检索)，"
                              f"正式验收须跑完整模型增强链")
            for tname, req in req_cols.items():
                for c in req:
                    if c not in set(have_cols.get(tname) or []):
                        errors.append(f"[{pid}] {tname} 缺列: {c}")
            want_stages = list(contract.get("required_stages") or [])
            if obs.get("model_chain"):
                want_stages += list(contract.get("model_stages") or [])
            missing_st = [x for x in want_stages if x not in (obs.get("stages_run") or [])]
            if missing_st:
                errors.append(f"[{pid}] 缺阶段: {missing_st}")
            for ckey, okey, label in (
                    ("index_status_enum", "index_status_values", "index_status"),
                    ("sensor_failure_enum", "sensor_failure_codes", "sensor failure_code"),
                    ("quality_status_enum", "quality_status_values", "quality_status"),
                    ("failure_code_enum", "failure_codes", "failure_code"),
                    ("trend_status_enum", "trend_status_values", "trend_status"),
                    ("vru_class_enum", "vru_class_values", "vru_class"),
                    ("turn_direction_enum", "turn_direction_values", "turn_direction"),
                    ("split_enum", "split_values", "clip split"),
                    ("camera_channel_enum", "camera_channel_values", "projection.channel")):
                allowed = contract.get(ckey)
                if allowed is not None:
                    bad = set(obs.get(okey) or []) - {str(a) for a in allowed}
                    if bad:
                        errors.append(f"[{pid}] {label} 非法枚举值: {sorted(bad)}")
            if contract.get("require_frozen_scope") and not obs.get("scope_frozen"):
                errors.append(f"[{pid}] scene 范围不是已提交分档清单(configs/ad_hardcase_scene_tiers.json)")
            if contract.get("require_sensor_manifest_verified") and not obs.get("sensor_manifest_verified"):
                errors.append(f"[{pid}] 传感器文件未按冻结 sensor manifest 复核")
            if contract.get("require_formal_sensor_freeze"):
                if obs.get("sensor_n_missing") != 0:
                    errors.append(f"[{pid}] sensor manifest 有 {obs.get('sensor_n_missing')} 个缺失文件"
                                  f"(--allow-missing 冻结只能做机制诊断，正式验收须零缺失)")
                if not obs.get("sensor_rollup_committed"):
                    errors.append(f"[{pid}] sensor rollup 未回填提交到 configs/ad_hardcase_scene_tiers.json")
            if contract.get("require_camera_sweep_manifest_verified") and not obs.get("camera_sweep_manifest_verified"):
                errors.append(f"[{pid}] 相机 sweeps 未按冻结 camera_sweeps manifest 复核")
            if contract.get("require_formal_camera_sweep_freeze"):
                if obs.get("camera_sweep_n_missing") != 0:
                    errors.append(f"[{pid}] camera_sweeps manifest 有 {obs.get('camera_sweep_n_missing')} 个缺失文件"
                                  f"(--allow-missing 冻结只能做机制诊断，正式验收须零缺失)")
                if not obs.get("camera_sweep_rollup_committed"):
                    errors.append(f"[{pid}] camera_sweeps rollup 未回填提交到 configs/ad_hardcase_scene_tiers.json")
                if not obs.get("camera_sweeps_match_index"):
                    errors.append(f"[{pid}] 冻结的 camera_sweeps 与 hc_sensor_index 相机非关键帧集合不一致")
            if obs.get("candidate_lidar_missing"):
                errors.append(f"[{pid}] hc_candidates 有 {obs['candidate_lidar_missing']} 行无有效点云点数"
                              f"(读取失败须路由到 hc_failures)")
            if obs.get("image_scope", "none") != "none":
                want_scope = contract.get("required_image_scope")
                if want_scope and obs.get("image_scope") != want_scope:
                    errors.append(f"[{pid}] J 阶段 image_scope={obs.get('image_scope')} 只覆盖部分相机帧，"
                                  f"只能作诊断（正式验收用 {want_scope}）")
                if contract.get("require_frozen_image_inputs") and not obs.get("image_inputs_frozen"):
                    errors.append(f"[{pid}] J 阶段 image_scope={obs.get('image_scope')} 读了未冻结的相机 sweeps"
                                  f"（清单有缺失、rollup 未回填或与 B 索引不一致），只能作诊断")
                if not obs.get("camera_frames_complete_ok"):
                    errors.append(f"[{pid}] hc_camera_frames 与本档应解码的相机帧集合不一致（缺帧/多帧/重复）")
                if obs.get("n_image_failed"):
                    errors.append(f"[{pid}] hc_camera_frames 有 {obs['n_image_failed']} 帧读取或解码失败（image_ok=false）")
            elif contract.get("require_camera_frames"):
                errors.append(f"[{pid}] 未运行 J 阶段（VOLC_HC_IMAGE_SCOPE=none），缺 hc_camera_frames")
            vdim = contract.get("embedding_dim")
            if obs.get("model_chain") and vdim:
                vi = obs.get("embedding_vector") or {}
                if not vi.get("is_fixed_size_list") or vi.get("dim") != int(vdim):
                    errors.append(f"[{pid}] hc_event_embeddings.embedding 须为 fixed_size_list[{vdim}]，实际 {vi}")
            checks = [
                ("index_key_unique", "B 索引 filename 非唯一键或为空"),
                ("sensor_records_unique", "C 传感器记录 file_path 不唯一或为空"),
                ("sensor_failures_subset_ok", "D 传感器失败行不在 C 记录内或重复"),
                ("object_frames_unique", "hc_object_frames.ann_token 不唯一(去重失效/join 放大)"),
                ("object_ok_xor_failure_ok", "标注守恒破坏(每条须恰 ok 或进 hc_failures 之一)"),
                ("projection_pairs_unique", "hc_camera_projections (ann_token, cam_sd_token) 不唯一"),
                ("projection_full_camera_coverage_ok",
                 "投影标注集合 != 全部合格标注，或有标注没恰好覆盖 6 路相机(投影为空/漏标注/缺通道)"),
                ("lidar_support_covers_ok", "hc_lidar_support 未恰好覆盖全部合格标注"),
                ("lidar_failures_routed_ok", "点云读取失败未正确路由(须 ⊆ 合格标注且不进候选，候选点数不得为空)"),
                ("candidates_eq_rules_ok", "候选集合 != 按 params 从 hc_object_frames 重算的规则集合"),
                ("trends_eq_candidates_ok", "hc_trends 集合 != 候选集合"),
                ("events_eq_approaching_ok", "事件集合 != trend_status=approaching 的候选"),
                ("clips_ok", "回归集 clip 不 ⊆ 事件/漏事件/缺传感器记录"),
                ("scene_stats_cover_scope", "hc_scene_stats 行数 != 范围 scene 数"),
            ]
            if obs.get("model_chain"):
                checks += [("descriptions_eq_events_ok", "H 描述集合 != 事件集合或有空描述"),
                           ("embeddings_eq_events_ok", "H 向量集合 != 事件集合"),
                           ("query_results_ok", "I 检索结果名次不全或命中非事件行")]
            if contract.get("hardcase_skip_stage_i"):   # core 候选：I 不在本合同内，改查“确实没跑 I”
                checks = [c for c in checks if c[0] not in ("clips_ok", "scene_stats_cover_scope", "query_results_ok")]
                checks.append(("no_stage_i_ok", "core 候选跑了 I 或产出了 I 表（应由 pipeline_ad_hardcase_query 完成）"))
            for okey, msg in checks:
                if not obs.get(okey):
                    errors.append(f"[{pid}] {msg}")

    # 13b2. 难例挖掘独立 I 候选：从落盘表重算的门禁逐项要求
    if contract.get("hardcase_query_output"):
        obs = result.get("ad_hardcase_query") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] 独立 I 候选产出不可回读")
        else:
            gates = obs.get("gates") or {}
            want = list(contract.get("required_query_gates") or ())
            if obs.get("model_chain"):
                want += list(contract.get("required_query_model_gates") or ())
            for gate in want:
                if not gates.get(gate):
                    errors.append(f"[{pid}] 独立 I 门禁未过: {gate}")

    # 13c. AD 视频处理 pipeline：入湖 + 取帧作为一条验收
    if contract.get("video_chain_output"):
        obs = result.get("ad_video_chain") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] 入湖或取帧结果不可回读: {obs.get('error')}")
        else:
            for gate in contract.get("video_chain_required_gates") or ():
                if not (obs.get("gates") or {}).get(gate):
                    errors.append(f"[{pid}] 门禁未过: {gate} {obs.get('details')}")
            errors += list(obs.get("sub_errors") or [])

    # 14. AD 视频入湖（A–E）：输入冻结 + 从产物复算的入湖门禁 + 失败码枚举 + dataloader 冻结指纹
    if contract.get("video_ingest_output"):
        obs = result.get("ad_video_ingest") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] ad_video 入湖产物不可回读")
        else:
            for gate, ok in (obs.get("gates") or {}).items():
                if not ok:
                    errors.append(f"[{pid}] 入湖门禁 {gate} 不过: {(obs.get('gate_detail') or {}).get(gate)}")
            missing_g = [x for x in (contract.get("required_gates") or []) if x not in (obs.get("gates") or {})]
            if missing_g:
                errors.append(f"[{pid}] 缺入湖门禁: {missing_g}")
            missing_st = [x for x in (contract.get("required_stages") or []) if x not in (obs.get("stages_run") or [])]
            if missing_st:
                errors.append(f"[{pid}] 缺阶段: {missing_st}")
            for tname, req in (contract.get("video_required_columns") or {}).items():
                have = set((obs.get("columns") or {}).get(tname) or [])
                for c in req:
                    if c not in have:
                        errors.append(f"[{pid}] {tname} 缺列: {c}")
            allowed = contract.get("failure_code_enum")
            if allowed is not None:
                bad = set(obs.get("failure_counts") or {}) - {str(a) for a in allowed}
                if bad:
                    errors.append(f"[{pid}] failure_code 非法枚举值: {sorted(bad)}")
            if contract.get("require_zero_failures") and sum((obs.get("failure_counts") or {}).values()):
                errors.append(f"[{pid}] 有失败帧 {obs.get('failure_counts')}（nuscenes 档重编码输入不应有失败）")
            if not obs.get("bag_rollup_ok"):
                errors.append(f"[{pid}] bag rollup 与 run_result 声明不符")
            if not obs.get("stream_rollup_ok"):
                errors.append(f"[{pid}] stream rollup 与产物不符（dataloader 冻结输入指纹失效）")
            if not obs.get("frames_table_rollup_ok") or not obs.get("streams_table_rollup_ok"):
                errors.append(f"[{pid}] dataloader 冻结的 Lance 表内容指纹缺失或与产物不符")
            if contract.get("require_frozen_bags"):
                if not obs.get("scope_frozen") or not obs.get("bag_rollup_committed"):
                    errors.append(f"[{pid}] bag rollup 未冻结提交到 configs/ad_video_tiers.json（未冻结输入只能诊断）")
                if obs.get("bag_verify_mode") != "sha":
                    errors.append(f"[{pid}] bag 只按字节数复核（--verify-bags size），正式验收须逐文件 sha256")

    # 15. AD 视频 dataloader（F–I）：M1 冻结输入、逐目标 RGB oracle、GOP range 计划。
    if contract.get("video_dataloader_output"):
        obs = result.get("ad_video_dataloader") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] ad_video dataloader 产物不可回读")
        else:
            gates = obs.get("gates") or {}
            for gate, ok in gates.items():
                if not ok:
                    errors.append(f"[{pid}] dataloader 门禁 {gate} 不过")
            for gate in contract.get("video_dataloader_required_gates") or []:
                if gate not in gates:
                    errors.append(f"[{pid}] dataloader 缺必需门禁 {gate}（未执行不能算通过）")
            spec = obs.get("tensor_spec") or {}
            for key, want in (contract.get("video_dataloader_tensor_spec") or {}).items():
                if spec.get(key) != want:
                    errors.append(f"[{pid}] 张量规格 {key}={spec.get(key)!r}，合同要求 {want!r}")
            for name, required in (contract.get("video_dataloader_required_columns") or {}).items():
                missing = sorted(set(required) - set((obs.get("columns") or {}).get(name) or []))
                if missing:
                    errors.append(f"[{pid}] dataloader 输出 {name} 缺列 {missing}")

    # 16. 难例挖掘 + 视频取帧联合产线：S2 冻结清单 + 全部 runner × 路线与独立 oracle 逐目标一致（重新对拍）
    if contract.get("hardcase_video_output"):
        obs = result.get("ad_hardcase_video") or {}
        if not obs.get("readable"):
            errors.append(f"[{pid}] 联合产线对拍不可复现: {obs.get('error')}")
        else:
            gates = obs.get("gates") or {}
            for gate, ok in gates.items():
                if not ok:
                    errors.append(f"[{pid}] 联合门禁 {gate} 不过")
            for gate in contract.get("hardcase_video_required_gates") or []:
                if gate not in gates:
                    errors.append(f"[{pid}] 联合产线缺必需门禁 {gate}（未执行不能算通过）")
            mx = obs.get("matrix") or {}
            if mx.get("missing_routes"):
                errors.append(f"[{pid}] matrix 表缺路线 {mx['missing_routes']}")
            bound = mx.get("bound_to_recheck") or {}
            if not bound.get("ok"):
                errors.append(f"[{pid}] 落盘 matrix 与本次独立重算不逐键一致"
                              f"（多/缺/重复键或键以外任一列不同）: {bound.get('differences') or bound}")
            if not mx.get("all_match") or not mx.get("unique_keys"):
                errors.append(f"[{pid}] matrix 表逐目标与 oracle 不一致或有重复: {mx.get('per_route')}")
            for name, required in (contract.get("hardcase_video_required_columns") or {}).items():
                missing = sorted(set(required) - set((obs.get("columns") or {}).get(name) or []))
                if missing:
                    errors.append(f"[{pid}] {name} 缺列 {missing}")

    return errors


def validate_contract(contract: Mapping[str, Any]) -> list[str]:
    """golden contract 本身的结构自检（防配置写错）。"""
    errors: list[str] = []
    if not contract.get("pipeline_id"):
        errors.append("contract 缺 pipeline_id")
    eff = contract.get("expected_filter_effect")
    if eff is not None and eff not in ("has_kept_and_dropped", "none"):
        errors.append(f"expected_filter_effect 非法: {eff!r}")
    for col, dim in (contract.get("vector_columns") or {}).items():
        if not isinstance(dim, int) or dim <= 0:
            errors.append(f"vector_columns[{col}] 维度须正整数: {dim!r}")
    for jcol, spec in (contract.get("json_columns") or {}).items():
        if not isinstance(spec, Mapping):
            errors.append(f"json_columns[{jcol}] 须为对象")
            continue
        if not isinstance(spec.get("required_keys", []), list):
            errors.append(f"json_columns[{jcol}].required_keys 须为数组")
        if not isinstance(spec.get("enums", {}), Mapping):
            errors.append(f"json_columns[{jcol}].enums 须为对象")
    fb = contract.get("fixture_bundle")
    if fb is not None and (not isinstance(fb, str) or not fb.startswith("configs/fixture_freeze/")):
        errors.append("fixture_bundle 须为仓库内冻结记录路径 configs/fixture_freeze/*.json")
    ide = contract.get("id_expectations")
    if ide is not None:
        if not isinstance(ide, Mapping) or not all(ide.get(k) for k in ("expected", "id_field", "manifest")):
            errors.append("id_expectations 须为对象且含 expected / id_field / manifest（manifest 记录期望文件 sha256）")
        elif not contract.get("lance_outputs"):
            errors.append("id_expectations 需要 lance_outputs（从主产物读 ID 列）")
    df = contract.get("derived_frame")
    if df is not None:
        if not isinstance(df, Mapping):
            errors.append("derived_frame 须为对象")
        else:
            for k in ("segments_output", "frames_output", "failures_output"):
                if not df.get(k):
                    errors.append(f"derived_frame 缺 {k}")
            for k in ("required_frame_columns", "required_failure_columns", "allowed_failure_codes"):
                if k in df and not isinstance(df[k], list):
                    errors.append(f"derived_frame.{k} 须为数组")
    # PDF 深度合同结构自检
    if contract.get("pages_output"):
        for k in ("documents_output", "pages_output", "blocks_output", "chunks_output", "failures_output"):
            if not isinstance(contract.get(k), str) or not contract.get(k):
                errors.append(f"pdf 深度合同缺/非法输出表名: {k}")
        for k in ("text_source_enum", "ocr_status_enum", "document_status_enum",
                  "failure_scope_enum", "allowed_failure_codes",
                  "required_document_columns", "required_page_columns", "required_block_columns",
                  "required_chunk_columns", "required_failure_columns", "parent_link_checks"):
            if k in contract and not isinstance(contract[k], list):
                errors.append(f"pdf 深度合同 {k} 须为数组")
        for k in ("text_source_rules", "conservation"):
            if k in contract and not isinstance(contract[k], Mapping):
                errors.append(f"pdf 深度合同 {k} 须为对象")
    # AD 视频入湖合同结构自检
    if contract.get("video_ingest_output"):
        for k in ("required_gates", "required_stages", "failure_code_enum"):
            if k in contract and not isinstance(contract[k], list):
                errors.append(f"ad 视频入湖合同 {k} 须为数组")
        if "video_required_columns" in contract and not isinstance(contract["video_required_columns"], Mapping):
            errors.append("ad 视频入湖合同 video_required_columns 须为对象")
    # AD 视频 dataloader 合同结构自检：必须列出必需门禁，否则“没跑的门禁”会被当成通过
    if contract.get("video_dataloader_output"):
        rg = contract.get("video_dataloader_required_gates")
        if not isinstance(rg, list) or not rg:
            errors.append("ad 视频 dataloader 合同须有非空 video_dataloader_required_gates 数组")
        for k in ("video_dataloader_required_columns", "video_dataloader_tensor_spec"):
            if k in contract and not isinstance(contract[k], Mapping):
                errors.append(f"ad 视频 dataloader 合同 {k} 须为对象")
    # 联合产线合同结构自检：必需门禁、路线与 runner 都不能为空（否则“没跑的路线”会被当成通过）
    if contract.get("hardcase_video_output"):
        for k in ("hardcase_video_required_gates", "hardcase_video_required_paths", "hardcase_video_required_runners"):
            if not isinstance(contract.get(k), list) or not contract.get(k):
                errors.append(f"联合产线合同须有非空 {k} 数组")
        if "hardcase_video_required_columns" in contract and \
                not isinstance(contract["hardcase_video_required_columns"], Mapping):
            errors.append("联合产线合同 hardcase_video_required_columns 须为对象")
    # AD 深度合同结构自检
    if contract.get("frames_output"):
        for k in ("objects_output", "samples_output", "frames_output", "sensors_output",
                  "calibrations_output", "ego_poses_output", "failures_output"):
            if not isinstance(contract.get(k), str) or not contract.get(k):
                errors.append(f"ad 深度合同缺/非法输出表名: {k}")
        for k in ("channel_enum", "modality_enum", "failure_code_enum", "failure_scope_enum",
                  "parent_link_checks", "required_object_columns", "required_frame_columns",
                  "required_failure_columns"):
            if k in contract and not isinstance(contract[k], list):
                errors.append(f"ad 深度合同 {k} 须为数组")
        for k in ("conservation", "natural_key_unique", "json_structure_columns"):
            if k in contract and not isinstance(contract[k], Mapping):
                errors.append(f"ad 深度合同 {k} 须为对象")
    return errors
