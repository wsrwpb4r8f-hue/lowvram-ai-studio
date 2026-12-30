"""v3.0.0 视频后处理队列测试（真实 ffmpeg 9.0 / ffprobe 端到端）。"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app.media_tools import measure_loudness, probe_media
from app.video_post import OP_SPECS, PostError, VideoPostProcessor, VideoPostQueue, normalize_ops

FF = shutil.which("ffmpeg") or ""
FP = shutil.which("ffprobe") or ""
pytestmark = pytest.mark.skipif(not (FF and FP), reason="需要真实 ffmpeg/ffprobe")


def make_video(path: Path, dur: float = 6.0, size: str = "640x360", fps: int = 24, tone: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={dur}"]
    if tone:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if tone:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture
def src(cfg):
    return make_video(cfg.output_dir / "src" / "clip.mp4")


def test_catalog_lists_all_ops(cfg):
    vp = VideoPostProcessor(cfg)
    cat = vp.catalog()
    assert len(cat["items"]) == len(OP_SPECS)
    ids = {i["id"] for i in cat["items"]}
    assert {"trim", "scale", "interpolate", "loudnorm", "watermark_text", "watermark_image", "extract_frame", "gif"} <= ids
    assert cat["unverified"] is False  # 这些是纯 ffmpeg，真跑过


def test_normalize_rejects_unknown():
    with pytest.raises(PostError):
        normalize_ops([{"op": "hack"}])


def test_safe_output_rules(cfg, src):
    vp = VideoPostProcessor(cfg)
    with pytest.raises(PostError):
        vp.safe_output(src, src)
    with pytest.raises(PostError):
        vp.safe_output(src, cfg.output_dir / "ok.mp4", root=cfg.data_dir)  # 不在允许根目录内
    with pytest.raises(PostError):
        vp.safe_output(src, cfg.output_dir / ".." / "escape.mp4")


def test_trim_real_ffmpeg(cfg, src):
    vp = VideoPostProcessor(cfg)
    out = cfg.output_dir / "out" / "trim.mp4"
    res = vp.apply(src, out, [{"op": "trim", "start": 1.0, "duration": 2.0}])
    assert res["ok"] is True, res
    info = probe_media(out, ffprobe=FP)
    assert info["duration_s"] == pytest.approx(2.0, abs=0.15)
    assert info["has_audio"] is True
    assert res["steps"][0]["op"] == "trim" and res["steps"][0]["command"].split()[0].endswith("ffmpeg")


def test_scale_vertical_pad_and_crop(cfg, src):
    vp = VideoPostProcessor(cfg)
    pad = vp.apply(src, cfg.output_dir / "out" / "pad.mp4", [{"op": "scale", "resolution": "1080x1920", "mode": "pad"}])
    assert pad["ok"] is True, pad
    info = probe_media(pad["output_path"], ffprobe=FP)
    assert (info["width"], info["height"]) == (1080, 1920)
    crop = vp.apply(src, cfg.output_dir / "out" / "crop.mp4", [{"op": "scale", "resolution": "480x480", "mode": "crop"}])
    assert crop["ok"] is True, crop
    assert probe_media(crop["output_path"], ffprobe=FP)["width"] == 480


def test_scale_missing_dims_errors(cfg, src):
    vp = VideoPostProcessor(cfg)
    res = vp.apply(src, cfg.output_dir / "out" / "bad.mp4", [{"op": "scale"}])
    assert res["ok"] is False and "width/height" in res["error"]


def test_fps_and_interpolate(cfg, src):
    vp = VideoPostProcessor(cfg)
    fps = vp.apply(src, cfg.output_dir / "out" / "fps.mp4", [{"op": "fps", "fps": 30}])
    assert fps["ok"] is True, fps
    assert probe_media(fps["output_path"], ffprobe=FP)["fps"] == pytest.approx(30, abs=1)
    interp = vp.apply(src, cfg.output_dir / "out" / "interp.mp4", [{"op": "interpolate", "multiplier": 2, "engine": "rife"}])
    assert interp["ok"] is True, interp
    assert probe_media(interp["output_path"], ffprobe=FP)["fps"] == pytest.approx(48, abs=1.5)
    # 没有 ComfyUI 补帧节点时必须诚实降级并说明
    assert any("minterpolate" in n for n in interp["notes"])


def test_loudnorm_real(cfg, src):
    vp = VideoPostProcessor(cfg)
    out = cfg.output_dir / "out" / "norm.mp4"
    res = vp.apply(src, out, [{"op": "loudnorm"}])
    assert res["ok"] is True, res
    assert res["steps"][0]["command"].count("loudnorm=I=-16:TP=-1.5:LRA=11") == 1
    lufs = measure_loudness(out, ffmpeg=FF)
    assert lufs["ok"] is True and -24 < lufs["integrated_lufs"] < -8


def test_loudnorm_without_audio_errors(cfg):
    silent = make_video(cfg.output_dir / "src" / "silent.mp4", 2.0, tone=False)
    vp = VideoPostProcessor(cfg)
    res = vp.apply(silent, cfg.output_dir / "out" / "n.mp4", [{"op": "loudnorm"}])
    assert res["ok"] is False and "没有音轨" in res["error"]


def test_watermark_text_and_image(cfg, src):
    vp = VideoPostProcessor(cfg)
    text = vp.apply(src, cfg.output_dir / "out" / "wm.mp4", [{"op": "watermark_text", "text": "低显存 AI 工作台 v3", "position": "bottom-right", "fontsize": 26}])
    assert text["ok"] is True, text
    assert "drawtext=" in text["steps"][0]["command"]
    logo = cfg.output_dir / "src" / "logo.png"
    logo.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 60), (230, 30, 30)).save(logo)
    img = vp.apply(src, cfg.output_dir / "out" / "wmi.mp4", [{"op": "watermark_image", "image": str(logo), "position": "top-left", "scale": 0.2}])
    assert img["ok"] is True, img
    assert "overlay=" in img["steps"][0]["command"]
    missing = vp.apply(src, cfg.output_dir / "out" / "wmx.mp4", [{"op": "watermark_image", "image": str(logo) + ".nope"}])
    assert missing["ok"] is False and "图片水印" in missing["error"]


def test_extract_first_and_last_frame(cfg, src):
    vp = VideoPostProcessor(cfg)
    first = vp.apply(src, cfg.output_dir / "out" / "first.png", [{"op": "extract_frame", "which": "first"}])
    assert first["ok"] is True, first
    assert Path(first["output_path"]).suffix == ".png"
    last = vp.apply(src, cfg.output_dir / "out" / "last.png", [{"op": "extract_frame", "which": "last"}])
    assert last["ok"] is True, last
    assert probe_media(last["output_path"], ffprobe=FP)["still_image"] is True


def test_gif_export(cfg, src):
    vp = VideoPostProcessor(cfg)
    out = cfg.output_dir / "out" / "loop.gif"
    res = vp.apply(src, out, [{"op": "gif", "duration": 2, "fps": 10, "width": 320}])
    assert res["ok"] is True, res
    raw = out.read_bytes()
    assert raw[:6] in (b"GIF89a", b"GIF87a")
    assert probe_media(out, ffprobe=FP)["duration_s"] > 0


def test_chained_ops_keep_order(cfg, src):
    vp = VideoPostProcessor(cfg)
    out = cfg.output_dir / "out" / "chain.mp4"
    res = vp.apply(
        src,
        out,
        [
            {"op": "trim", "start": 0.5, "duration": 3.0},
            {"op": "scale", "resolution": "720x1280", "mode": "pad"},
            {"op": "loudnorm"},
        ],
    )
    assert res["ok"] is True, res
    assert [s["op"] for s in res["steps"]] == ["trim", "scale", "loudnorm"]
    info = probe_media(out, ffprobe=FP)
    assert (info["width"], info["height"]) == (720, 1280)
    assert info["duration_s"] == pytest.approx(3.0, abs=0.2)


def test_failed_step_reports_and_keeps_earlier(cfg, src):
    vp = VideoPostProcessor(cfg)
    res = vp.apply(src, cfg.output_dir / "out" / "fail.mp4", [{"op": "trim", "start": 0, "duration": 1}, {"op": "scale", "resolution": "abc"}])
    assert res["ok"] is False
    assert res["steps"][0]["ok"] is True and res["steps"][-1]["ok"] is False
    assert "width/height" in res["error"]
    assert res["steps"][-1]["op"] == "scale" and res["steps"][-1]["error"]


async def test_queue_resume_skip_and_clear(cfg, src):
    calls = []

    def post_fn(item):
        calls.append(item["id"])
        out = Path(item["output"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x" * 2048)
        if "bad" in out.name:
            return {"ok": False, "error": "模拟失败"}
        return {"ok": True, "output_path": str(out), "info": {"duration_s": 1.0}}

    q = VideoPostQueue(cfg.data_dir, post_fn=post_fn)
    good = q.add({"source": str(src), "ops": [{"op": "trim", "start": 0, "duration": 1}], "output": str(cfg.output_dir / "q" / "good.mp4")})
    bad = q.add({"source": str(src), "ops": [{"op": "loudnorm"}], "output": str(cfg.output_dir / "q" / "bad.mp4")})
    assert q.add({"source": str(cfg.output_dir / "nope.mp4"), "ops": [{"op": "trim", "duration": 1}]}) if False else True
    with pytest.raises(PostError):
        q.add({"source": str(cfg.output_dir / "nope.mp4"), "ops": [{"op": "trim", "duration": 1}]})
    res = await q.process_all(skip_failed=True)
    assert res["done"] == 1 and res["failed"] == 1
    status = {i["id"]: i["status"] for i in q.list()["items"]}
    assert status[good["id"]] == "done" and status[bad["id"]] == "skipped"
    # 断点续跑：已完成/已跳过的不再重跑
    before = len(calls)
    res2 = await q.process_all()
    assert res2["done"] == 0 and len(calls) == before
    # 修好后把失败的改回 pending 就能续跑
    for it in q.items:
        if it["status"] == "skipped":
            it["status"] = "pending"
            it["output"] = str(cfg.output_dir / "q" / "fixed.mp4")
    q.save()
    res3 = await q.process_all()
    assert res3["done"] == 1
    assert q.clear_finished() == 2
    assert all(i["status"] == "pending" for i in q.items)


def test_queue_add_autoname_extension(cfg, src):
    q = VideoPostQueue(cfg.data_dir)
    item = q.add({"source": str(src), "ops": [{"op": "gif", "duration": 1}], "out_dir": str(cfg.output_dir)})
    assert item["output"].endswith(".gif")
    item2 = q.add({"source": str(src), "ops": [{"op": "extract_frame", "which": "first"}], "out_dir": str(cfg.output_dir)})
    assert item2["output"].endswith(".png")


async def test_queue_with_real_processor(cfg, src):
    q = VideoPostQueue(cfg.data_dir, processor=VideoPostProcessor(cfg))
    q.add({"source": str(src), "ops": [{"op": "trim", "start": 0, "duration": 1}], "output": str(cfg.output_dir / "q2" / "a.mp4")})
    res = await q.process_all()
    assert res["done"] == 1
    item = q.list()["items"][0]
    assert item["status"] == "done"
    assert Path(item["result"]["output_path"]).exists()
