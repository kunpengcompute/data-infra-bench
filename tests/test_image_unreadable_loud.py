"""图像坏输入 loud fail(不静默丢)+ file_manifest 相对路径两引擎同源解析(设计裁定 2026-08-05 裁定)。

根因:manifest 存别机绝对路径 → 本机文件不存在 → 旧 `except: return False` 静默丢 → 整批滤空、
"0 行成功"误当正常。修:①图读不到/解不出/文件缺 → **raise(loud fail)**,只有读到但越界才 False;
②daft data 与 DJ jsonl 用同一份已解析路径(相对→数据根,绝对/URI 不动),指纹按原始相对行;
③禁 benchmark 以 VOLC_OFFICIAL_MEDIA_DROP_ERRORS=1 运行。
"""
from __future__ import annotations

import json

import numpy as np
import pytest


def _img(tmp_path, name="i.jpg", w=200, h=120):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path / name
    cv2.imwrite(str(p), (np.random.rand(h, w, 3) * 255).astype("uint8"))
    return p


# ---------------- 图算子:读到=按阈值判;读不到=raise ----------------
def test_real_image_filters_by_threshold(tmp_path):
    pytest.importorskip("cv2")
    from ops.image_ops import (dj_image_aspect_ratio_ok, dj_image_shape_ok, dj_image_size_ok)
    p = _img(tmp_path, w=200, h=120)
    assert dj_image_shape_ok(str(p), min_width=10, max_width=1000, min_height=10, max_height=1000) is True
    assert dj_image_shape_ok(str(p), min_width=500) is False          # 读到但尺寸越界 → False(合法过滤)
    assert dj_image_aspect_ratio_ok(str(p), min_ratio=0.1, max_ratio=10.0) is True
    assert dj_image_size_ok(str(p), min_size=1, max_size=10**9) is True
    assert dj_image_size_ok(str(p), min_size=10**9) is False          # 读到但字节越界 → False


@pytest.mark.parametrize("fn_name", [
    "dj_image_shape_ok", "dj_image_aspect_ratio_ok", "dj_image_size_ok", "dj_image_face_count_ok"])
def test_missing_file_raises_not_false(fn_name):
    pytest.importorskip("cv2")
    import ops.image_ops as I
    fn = getattr(I, fn_name)
    with pytest.raises(Exception) as ei:                             # 文件缺 → raise,绝不 return False
        fn("/no/such/machineB/img.jpg")
    assert not isinstance(ei.value, AssertionError)


def test_corrupt_image_raises(tmp_path):
    pytest.importorskip("cv2")
    from ops.image_ops import ImageUnreadableError, dj_image_shape_ok
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a real jpeg")                              # 存在但解不出
    with pytest.raises(ImageUnreadableError):
        dj_image_shape_ok(str(bad))


def test_dedup_key_raises_on_unreadable(tmp_path):
    pytest.importorskip("cv2")
    from ops.image_ops import ImageUnreadableError, image_dedup_key
    assert len(image_dedup_key(str(_img(tmp_path)))) == 64          # 真图 → 64bit aHash
    with pytest.raises(ImageUnreadableError):                       # 坏输入不再 ERR:path 溜过
        image_dedup_key("/no/such/img.jpg")


def test_cv2_missing_raises_not_silent(monkeypatch, tmp_path):
    # cv2 缺是配置错误 → loud 抛,不对每张图静默 False
    import builtins
    import ops.image_ops as I
    real_import = builtins.__import__

    def fake(name, *a, **k):
        if name == "cv2":
            raise ImportError("no cv2")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError):
        I._read_image("/whatever.jpg")


# ---------------- input_loader:两引擎同源解析 + 指纹按原始 ----------------
def test_manifest_relative_resolves_both_engines(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    (tmp_path / "raw").mkdir()
    img = _img(tmp_path / "raw", name="x.jpg")                      # 真文件在数据根下
    (tmp_path / "m.jsonl").write_text(
        json.dumps({"file_path": "raw/x.jpg"}) + "\n", encoding="utf-8")  # 相对路径

    from runner.input_loader import build_file_manifest_input
    r = build_file_manifest_input({"kind": "file_manifest", "field": "file_path",
                                   "manifest_path": "m.jsonl", "rows": 1})
    # daft data:已解析到数据根、文件真存在
    assert r["data"][0] == str(img) and (tmp_path / "raw" / "x.jpg").exists()
    # DJ jsonl:同源已解析(非原始相对 manifest),且路径存在
    assert r["jsonl_path"] != str(tmp_path / "m.jsonl")
    dj_rows = [json.loads(l) for l in open(r["jsonl_path"]) if l.strip()]
    assert dj_rows[0]["file_path"] == str(img)                      # DJ 与 daft 同一已解析路径
    # 指纹按**原始相对行**算(不含机器绝对前缀)
    assert r["input_fingerprint"]


def test_manifest_absolute_and_uri_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    (tmp_path / "m.jsonl").write_text(
        json.dumps({"file_path": "/abs/a.jpg"}) + "\n"
        + json.dumps({"file_path": "https://h/b.jpg"}) + "\n", encoding="utf-8")
    from runner.input_loader import build_file_manifest_input
    r = build_file_manifest_input({"kind": "file_manifest", "field": "file_path",
                                   "manifest_path": "m.jsonl", "rows": 2})
    assert set(r["data"]) == {"/abs/a.jpg", "https://h/b.jpg"}      # 绝对/URI 原样不动


# ---------------- benchmark 禁止静默丢行开关 ----------------
def test_drop_errors_env_refuses_run(monkeypatch):
    rp = pytest.importorskip("runner.run_perf_suite")
    monkeypatch.setenv("VOLC_OFFICIAL_MEDIA_DROP_ERRORS", "1")
    with pytest.raises(SystemExit):
        rp._assert_no_silent_media_drop()
    monkeypatch.delenv("VOLC_OFFICIAL_MEDIA_DROP_ERRORS", raising=False)
    assert rp._assert_no_silent_media_drop() is None               # 未设 → 放行


# ---------------- portable_data_path:build 脚本吐相对路径(通用可移植)----------------
def test_portable_data_path_relativizes_under_root(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLC_DE_BENCH_ROOT", str(tmp_path))
    from importlib import reload
    import paths as P
    reload(P)
    # 数据根下的绝对路径 → 相对(跨机可移植)
    assert P.portable_data_path(tmp_path / "raw" / "x.jpg") == "raw/x.jpg"
    # 数据根外 → 保持绝对(无法相对化)
    assert P.portable_data_path("/elsewhere/y.jpg") == "/elsewhere/y.jpg"
    # URI / 已相对 → 原样
    assert P.portable_data_path("https://h/z.jpg") == "https://h/z.jpg"
    assert P.portable_data_path("raw/already_rel.jpg") == "raw/already_rel.jpg"
    # 与 resolve_data_path 互逆
    assert str(P.resolve_data_path(P.portable_data_path(tmp_path / "raw" / "x.jpg"))) == str(tmp_path / "raw" / "x.jpg")
