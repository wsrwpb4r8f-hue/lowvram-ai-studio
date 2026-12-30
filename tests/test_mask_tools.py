"""v3.0.0 抠图 / 蒙版测试（纯 Pillow+NumPy 真跑；外部引擎只测探测与命令约束）。"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest
from PIL import Image

from app.mask_tools import (
    REMBG_MODELS,
    MaskError,
    MattingService,
    apply_mask_ops,
    cutout,
    load_image,
    mask_stats,
    preview_checkerboard,
    process_canvas,
    to_mask,
)


def png_bytes(size=(60, 40), color=(200, 60, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def mask_bytes(box=(10, 10, 30, 30), size=(60, 40)) -> bytes:
    img = Image.new("L", size, 0)
    img.paste(255, box)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_mask_ops_change_coverage_in_expected_direction():
    m = to_mask(load_image(mask_bytes()))
    base = mask_stats(m)["coverage"]
    dil, logs = apply_mask_ops(m, [{"op": "dilate", "radius": 3}])
    ero, _ = apply_mask_ops(m, [{"op": "erode", "radius": 3}])
    inv, _ = apply_mask_ops(m, [{"op": "invert"}])
    thr, _ = apply_mask_ops(m, [{"op": "threshold", "value": 200}])
    assert mask_stats(dil)["coverage"] > base
    assert mask_stats(ero)["coverage"] < base
    assert mask_stats(inv)["coverage"] == pytest.approx(1 - base, abs=0.02)
    assert mask_stats(thr)["coverage"] == pytest.approx(base, abs=0.02)
    assert any("扩张" in x for x in logs)


def test_feather_softens_edges():
    m = to_mask(load_image(mask_bytes()))
    sharp = apply_mask_ops(m, [])[0]
    soft = apply_mask_ops(m, [{"op": "feather", "radius": 4}])[0]
    import numpy as np

    s = np.asarray(sharp, dtype=np.uint8)
    f = np.asarray(soft, dtype=np.uint8)
    assert int(((f > 0) & (f < 255)).sum()) > int(((s > 0) & (s < 255)).sum())


def test_union_and_subtract(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    a.write_bytes(mask_bytes((0, 0, 20, 20)))
    b.write_bytes(mask_bytes((20, 20, 40, 40)))
    m = to_mask(load_image(a))
    uni, _ = apply_mask_ops(m, [{"op": "union", "with_image": str(b)}])
    sub, _ = apply_mask_ops(m, [{"op": "subtract", "with_image": str(b)}])
    assert mask_stats(uni)["pixels_on"] > mask_stats(m)["pixels_on"]
    assert mask_stats(sub)["pixels_on"] == mask_stats(m)["pixels_on"]  # 不相交时不变
    with pytest.raises(MaskError):
        apply_mask_ops(m, [{"op": "union"}])


def test_cutout_alpha_and_checkerboard():
    img = load_image(png_bytes())
    mask = to_mask(load_image(mask_bytes()))
    out = cutout(img, mask)
    assert out.mode == "RGBA"
    alpha = out.getchannel("A")
    assert alpha.getpixel((20, 20)) == 255
    assert alpha.getpixel((0, 0)) == 0
    prev = preview_checkerboard(out, 8)
    assert prev.mode == "RGB" and prev.size == img.size


def test_process_canvas_returns_preview_and_stats():
    res = process_canvas(png_bytes(), mask_bytes=mask_bytes(), feather=1.5, invert=True)
    assert res["ok"] is True
    assert base64.b64decode(res["png_b64"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert 0.0 <= res["stats"]["coverage"] <= 1.0
    assert "反相" in res["logs"]
    assert "不下载任何权重" in res["note"]


def test_process_canvas_mask_mode():
    res = process_canvas(png_bytes(), mask_bytes=mask_bytes(), mode="mask")
    assert res["ok"] is True
    img = Image.open(io.BytesIO(res["png_bytes"]))
    assert img.mode == "RGB"


def test_status_documents_licenses(cfg):
    svc = MattingService(cfg, comfy_caps_fn=lambda: {"sam3": False})
    st = svc.status()
    assert st["canvas"]["available"] is True
    assert st["rembg"]["available"] is False
    assert "bria-rmbg" in st["rembg"]["license"] and "付费" in st["rembg"]["license"]
    assert "SAM License" in st["sam3_comfy"]["license"]
    assert st["sam3_comfy"]["available"] is False
    assert {m["id"] for m in REMBG_MODELS} == {"u2net", "isnet-general-use", "u2netp", "isnet-anime"}
    assert svc.status()["unverified"] is True


def test_rembg_unavailable_is_honest(cfg):
    svc = MattingService(cfg)
    res = svc.remove_background(png_bytes())
    assert res["ok"] is False and res["degraded"] is True
    assert "未安装 rembg" in res["error"]
    assert any("rembg[cpu,cli]" in h for h in res["how_to"])
    assert "画布蒙版" in res["fallback"]


def test_rembg_command_forces_safe_model(cfg, tmp_path):
    calls = []

    def runner(cmd, timeout=0):
        calls.append(cmd)
        out = Path(cmd[-1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png_bytes())
        return {"returncode": 0, "stdout": "", "stderr": ""}

    cfg.set("matting.rembg_python", sys.executable)
    cfg.set("paths.temp_dir", str(tmp_path / "tmp"))
    svc = MattingService(cfg, run_fn=runner)
    assert svc.status()["rembg"]["available"] is True
    res = svc.remove_background(png_bytes(), model="u2net")
    assert res["ok"] is True, res
    cmd = calls[0]
    assert "-m" in cmd and "rembg" in cmd and "u2net" in cmd
    assert "bria-rmbg" not in cmd
    assert "isnet" not in cmd
    # 误填默认付费模型时强制换成 u2net
    calls.clear()
    res2 = svc.remove_background(png_bytes(), model="bria-rmbg")
    assert res2["ok"] is True and "u2net" in calls[0] and "bria-rmbg" not in calls[0]


def test_rembg_failure_reports_stderr(cfg, tmp_path):
    def runner(cmd, timeout=0):
        return {"returncode": 3, "stdout": "", "stderr": "onnxruntime not found"}

    cfg.set("matting.rembg_python", sys.executable)
    cfg.set("paths.temp_dir", str(tmp_path / "tmp"))
    svc = MattingService(cfg, run_fn=runner)
    res = svc.remove_background(png_bytes())
    assert res["ok"] is False and res["degraded"] is True
    assert "onnxruntime not found" in res["error"]


def test_sam3_hint_degraded_and_available(cfg):
    svc = MattingService(cfg, comfy_caps_fn=lambda: {"sam3": False})
    hint = svc.sam3_hint()
    assert hint["available"] is False and hint["degraded"] is True
    assert any("v0.20.0" in h for h in hint["how_to"])
    svc2 = MattingService(cfg, comfy_caps_fn=lambda: {"sam3": True})
    hint2 = svc2.sam3_hint()
    assert hint2["available"] is True and hint2["error"] == ""
