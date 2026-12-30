import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import storyboard
from app.config import Config
from app.server import AppContext, create_app

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _has_filter(name: str) -> bool:
    if not FFMPEG:
        return False
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=20).stdout
        return f" {name} " in out
    except Exception:
        return False


def make_clip(path: Path, seconds: float = 1.6, color: str = "red", size: str = "320x240") -> Path:
    """用 lavfi 生成带音轨的小视频（真实 ffmpeg）。"""
    cmd = [
        FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate=24:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return path


# ---------------- 拆镜 ----------------
def test_split_script_multiline_with_numbering():
    script = "1. 清晨的兰州黄河边，一个少女回头\n镜头2：镜头拉近她的眼睛\n3、她微微一笑，转身离开"
    scenes = storyboard.split_script(script, base_seed=500)
    assert len(scenes) == 3
    assert scenes[0]["prompt"].startswith("清晨的兰州黄河边")
    assert scenes[1]["prompt"].startswith("镜头拉近她的眼睛")
    assert scenes[2]["prompt"].startswith("她微微一笑")
    assert [s["seed"] for s in scenes] == [500, 1500, 2500]
    assert scenes[0]["shot_type"] == "远景" and scenes[1]["shot_type"] == "全景"
    assert len({s["id"] for s in scenes}) == 3


def test_split_script_single_sentence_and_commas():
    one = "雨夜霓虹街道，一列火车缓缓进站，慢镜头。"
    scenes = storyboard.split_script(one, max_shots=4)
    assert len(scenes) == 1 and scenes[0]["prompt"].startswith("雨夜霓虹街道")
    sents = "第一句画面。第二句画面。第三句画面。"
    scenes2 = storyboard.split_script(sents)
    assert len(scenes2) == 3
    long_one = "，".join([f"动作{i}" for i in range(12)]) + "。"
    scenes3 = storyboard.split_script(long_one, max_shots=4)
    assert 2 <= len(scenes3) <= 4


def test_split_script_empty_and_max_shots_merge():
    assert storyboard.split_script("   ") == []
    lines = "\n".join(f"线{i}" for i in range(10))
    scenes = storyboard.split_script(lines, max_shots=3)
    assert len(scenes) == 3
    assert "线8" in scenes[2]["prompt"] and "线9" in scenes[2]["prompt"]


def test_make_scene_extracts_shot_type_and_subtitle():
    sc = storyboard.make_scene("[特写] 她低声说 台词：「别回头」", 0, 7)
    assert sc["shot_type"] == "特写"
    assert sc["subtitle"] == "「别回头」"
    assert "特写" not in sc["prompt"]
    sc2 = storyboard.make_scene("他说“没事的”然后走开", 1, 9)
    assert sc2["subtitle"] == "没事的"
    assert sc2["frames"] in storyboard.DURATION_CHOICES_FRAMES


# ---------------- 提示词 ----------------
def test_ref2va_prompt_has_six_sections():
    text = storyboard.build_ref2va_prompt(
        subject_definition="<Subject 1> is the girl from <Picture 1>.",
        summary="[reference generation] test film",
        retention="<Subject 1> (appears in [Shot 1]): fully_preserved",
        detailed_description="[Shot 1] close-up shot, she smiles.",
    )
    assert storyboard.validate_ref2va_sections(text)
    assert "overall_soundscape:" in text and "non_diegetic_music:" in text


def test_video_prompt_fl2va_and_ref2va_from_project():
    proj = storyboard.new_project(title="短片", script="少女回头看镜头。", character={"name": "小兰", "prompt_en": "1girl, hanfu", "ref_image_path": "/tmp/ref.png"})
    sc = proj["scenes"][0]
    sc["subtitle"] = "你好"
    p_fl = storyboard.build_video_prompt(sc, proj, "minimax_h3_fl2va_pruned")
    assert "<Picture 1> belongs to [Shot 1] at 0.00 seconds." in p_fl
    assert "overall_soundscape:" in p_fl and "你好" in p_fl
    p_ref = storyboard.build_video_prompt(sc, proj, "minimax_h3_ref2va_pruned")
    assert storyboard.validate_ref2va_sections(p_ref)
    assert "<Subject 1>" in p_ref and "<Picture 1>" in p_ref and "[reference generation]" in p_ref


def test_compose_image_prompt_binds_character_and_style():
    proj = storyboard.new_project(script="海边的灯塔。", character={"prompt_en": "1boy, red scarf"})
    proj["style_prompt"] = "电影感"
    sc = proj["scenes"][0]
    p = storyboard.compose_image_prompt(sc, proj)
    assert p.startswith("1boy, red scarf") and "海边的灯塔" in p and "电影感" in p


# ---------------- 存储 ----------------
def test_store_roundtrip_list_export_delete(tmp_path):
    store = storyboard.StoryboardStore(tmp_path)
    proj = storyboard.new_project(title="测试片", script="一。二。")
    store.save(proj)
    loaded = store.load(proj["id"])
    assert loaded["title"] == "测试片" and len(loaded["scenes"]) == 2
    items = store.list()
    assert items and items[0]["id"] == proj["id"] and items[0]["scene_count"] == 2
    exp = store.export(proj["id"])
    assert exp["schema"] == storyboard.SCHEMA and exp["project"]["id"] == proj["id"]
    assert store.delete(proj["id"]) is True
    assert store.load(proj["id"]) is None
    assert store.load("../../etc/passwd") is None


# ---------------- Runner（假执行器） ----------------
class FakeRunnerFns:
    def __init__(self, out_dir: Path, fail_on: str = ""):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.image_calls = []
        self.video_calls = []
        self.fail_on = fail_on

    async def image(self, req: dict) -> dict:
        self.image_calls.append(req)
        idx = len(self.image_calls)
        if self.fail_on == f"img{idx}":
            return {"ok": False, "error": "模拟出图失败"}
        p = self.out_dir / f"img_{idx}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        return {"ok": True, "path": str(p), "job_id": f"imgjob{idx}"}

    async def video(self, req: dict) -> dict:
        self.video_calls.append(req)
        idx = len(self.video_calls)
        if self.fail_on == f"vid{idx}":
            return {"ok": False, "error": "模拟出视频失败"}
        p = self.out_dir / f"vid_{idx}.mp4"
        p.write_bytes(b"FAKEVIDEO" + str(idx).encode())
        return {"ok": True, "path": str(p), "job_id": f"vidjob{idx}"}


async def test_runner_flow_resume_and_reset(tmp_path):
    store = storyboard.StoryboardStore(tmp_path / "data")
    fns = FakeRunnerFns(tmp_path / "out")
    runner = storyboard.StoryboardRunner(store, None, image_fn=fns.image, video_fn=fns.video)
    proj = storyboard.new_project(title="跑通", script="第一镜。第二镜。", aspect="16:9")
    store.save(proj)
    res = await runner.run(proj["id"])
    assert res["ok"] and res["status"] == "done"
    assert len(fns.image_calls) == 2 and len(fns.video_calls) == 2
    # 画面提示词包含镜头原文；视频请求是 i2v + data URL + FL2VA 首帧锚定
    assert "第一镜" in fns.image_calls[0]["prompt"]
    v0 = fns.video_calls[0]
    assert v0["mode"] == "i2v" and v0["image_b64"].startswith("data:image/png;base64,")
    assert "<Picture 1> belongs to [Shot 1] at 0.00 seconds." in v0["prompt"]
    assert v0["profile"] == "4" and v0["smart_inputs_chunker"] == "auto"
    # 再跑一次：已完成镜头全部跳过（断点续跑）
    res2 = await runner.run(proj["id"])
    assert res2["ok"] and len(fns.image_calls) == 2 and len(fns.video_calls) == 2
    # 调序不改种子，并重新编号 index
    p = store.load(proj["id"])
    order = [p["scenes"][1]["id"], p["scenes"][0]["id"]]
    seeds_before = {s["id"]: s["seed"] for s in p["scenes"]}
    r = runner.reorder(proj["id"], order)
    assert r["ok"] and [s["index"] for s in r["project"]["scenes"]] == [0, 1]
    assert {s["id"]: s["seed"] for s in r["project"]["scenes"]} == seeds_before
    assert runner.reorder(proj["id"], ["nope", "x"])["ok"] is False


async def test_runner_failure_stops_and_resume_skips_done(tmp_path):
    store = storyboard.StoryboardStore(tmp_path / "data")
    fns = FakeRunnerFns(tmp_path / "out", fail_on="vid2")
    runner = storyboard.StoryboardRunner(store, None, image_fn=fns.image, video_fn=fns.video)
    proj = storyboard.new_project(title="失败续跑", script="一。二。")
    store.save(proj)
    res = await runner.run(proj["id"])
    assert res["ok"] is False and res["status"] == "paused" and res["failed"] == 1
    p = store.load(proj["id"])
    assert p["scenes"][0]["status"] == "done"
    assert p["scenes"][1]["status"] == "failed" and "模拟出视频失败" in p["scenes"][1]["error"]
    # 修好后续跑：镜头 1 不再重做，镜头 2 的图已出也不用重出图
    fns.fail_on = ""
    res2 = await runner.run(proj["id"])
    assert res2["ok"] and res2["status"] == "done"
    # 镜头 1 完全跳过（不重出图不重出视频）；镜头 2 首帧图复用，只重试了失败的生视频（1 次失败 + 1 次成功 = 3 次视频调用）
    assert len(fns.image_calls) == 2 and len(fns.video_calls) == 3


async def test_runner_reroll_changes_seed_and_makes_ref2va_refs(tmp_path):
    store = storyboard.StoryboardStore(tmp_path / "data")
    fns = FakeRunnerFns(tmp_path / "out")
    runner = storyboard.StoryboardRunner(store, None, image_fn=fns.image, video_fn=fns.video)
    proj = storyboard.new_project(title="ref", script="一。", video={"model_type": "minimax_h3_ref2va_pruned"})
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"\x89PNG\r\n\x1a\n" + b"1" * 16)
    proj["character"]["ref_image_path"] = str(ref)
    store.save(proj)
    await runner.run(proj["id"])
    assert "ref_images_b64" in fns.video_calls[0] and fns.video_calls[0]["video_prompt_type"] == "I"
    old_seed = fns.image_calls[0]["seed"]
    sid = store.load(proj["id"])["scenes"][0]["id"]
    res = await runner.reroll_scene(proj["id"], sid)
    assert res["ok"]
    assert fns.image_calls[1]["seed"] == old_seed + 997
    assert store.load(proj["id"])["scenes"][0]["rerolls"] == 1
    res_bad = await runner.reroll_scene(proj["id"], "不存在")
    assert res_bad["ok"] is False


def test_runner_stop_flag_pauses(tmp_path):
    import asyncio

    store = storyboard.StoryboardStore(tmp_path / "data")
    fns = FakeRunnerFns(tmp_path / "out")
    runner = storyboard.StoryboardRunner(store, None, image_fn=fns.image, video_fn=fns.video)
    proj = storyboard.new_project(title="停", script="一。二。三。")
    store.save(proj)
    # 第一个镜头出图时用户点了停止：当前镜头跑完，后续镜头暂停并保留断点
    orig_image = fns.image

    async def image_then_stop(req):
        res = await orig_image(req)
        runner.stop(proj["id"])
        return res

    runner.image_fn = image_then_stop
    res = asyncio.run(runner.run(proj["id"]))
    assert res["status"] == "paused"
    assert len(fns.image_calls) == 1 and len(fns.video_calls) == 1
    assert store.load(proj["id"])["scenes"][0]["status"] == "done"


def test_update_scene_and_project(tmp_path):
    store = storyboard.StoryboardStore(tmp_path / "data")
    runner = storyboard.StoryboardRunner(store, None)
    proj = storyboard.new_project(title="改", script="一。")
    store.save(proj)
    sid = proj["scenes"][0]["id"]
    r = runner.update_scene(proj["id"], sid, {"prompt": "新词", "subtitle": "新字幕", "frames": 241})
    assert r["ok"] and r["scene"]["prompt"] == "新词" and r["scene"]["frames"] == 241 and r["scene"]["duration_s"] == round(241 / 24, 2)
    r2 = runner.update_project(proj["id"], {"title": "新片名", "video": {"resolution": "640x384"}, "character": {"name": "阿兰"}, "output": {"transition": "none"}})
    assert r2["project"]["title"] == "新片名" and r2["project"]["video"]["resolution"] == "640x384"
    assert r2["project"]["character"]["name"] == "阿兰" and r2["project"]["output"]["transition"] == "none"


# ---------------- ffmpeg ----------------
def test_build_concat_command_xfade_bgm_srt(tmp_path):
    scenes = [{"video_path": str(tmp_path / "a.mp4"), "duration_s": 5.0, "fps": 24}, {"video_path": str(tmp_path / "b.mp4"), "duration_s": 5.0, "fps": 24}]
    out = tmp_path / "out.mp4"
    cmd = storyboard.build_concat_command("ffmpeg", scenes, out, transition="fade", transition_duration=0.5, bgm_path=str(tmp_path / "bgm.mp3"), bgm_volume=0.3, srt_path=str(tmp_path / "s.srt"), resolution="832x480")
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fade:duration=0.5:offset=4.500" in fc
    assert "acrossfade=d=0.5" in fc
    assert "amix=inputs=2:duration=first" in fc and "volume=0.300" in fc
    assert "subtitles=" in fc and "s.srt" in fc
    assert "-stream_loop" in cmd and str(tmp_path / "bgm.mp3") in cmd
    assert cmd[-1] == str(out) and "-c:v" in cmd and "libx264" in cmd
    # 硬切
    cmd2 = storyboard.build_concat_command("ffmpeg", scenes, out, transition="none", srt_path="")
    fc2 = cmd2[cmd2.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=1" in fc2 and "xfade" not in fc2
    # 片段太短（< 1.5×转场）自动退回硬切
    short = [{"video_path": str(tmp_path / "a.mp4"), "duration_s": 0.5}, {"video_path": str(tmp_path / "b.mp4"), "duration_s": 0.5}]
    cmd3 = storyboard.build_concat_command("ffmpeg", short, out, transition="fade", transition_duration=0.5)
    assert "concat=n=2" in cmd3[cmd3.index("-filter_complex") + 1]
    with pytest.raises(ValueError):
        storyboard.build_concat_command("ffmpeg", [], out)


def test_srt_and_playlist_timing(tmp_path):
    scenes = [
        {"video_path": str(tmp_path / "1.mp4"), "duration_s": 5.0, "subtitle": "第一句", "title": "一"},
        {"video_path": str(tmp_path / "2.mp4"), "duration_s": 5.0, "subtitle": "", "title": "二"},
        {"video_path": str(tmp_path / "3.mp4"), "duration_s": 3.0, "subtitle": "第三句", "title": "三"},
    ]
    srt = storyboard.write_srt(scenes, tmp_path / "s.srt", transition_s=0.5)
    text = srt.read_text(encoding="utf-8")
    assert "第一句" in text and "第三句" in text and "第二句" not in text
    assert "00:00:00,000 --> 00:00:04,750" in text
    assert "00:00:09,000 --> 00:00:11,750" in text  # 第三镜：5+5+3 - 2*0.5 重叠 = 12，起点 9
    pl = storyboard.write_playlist(scenes, tmp_path / "p.m3u")
    ptxt = pl.read_text(encoding="utf-8")
    assert ptxt.startswith("#EXTM3U") and ptxt.count("#EXTINF") == 3


def test_assemble_degraded_without_ffmpeg(tmp_path, monkeypatch):
    scenes = [{"video_path": str(tmp_path / "a.mp4"), "duration_s": 5.0, "subtitle": "字幕", "title": "一"}]
    (tmp_path / "a.mp4").write_bytes(b"x")
    monkeypatch.setattr(storyboard, "find_ffmpeg", lambda config=None: "")
    asm = storyboard.FFmpegAssembler(config=None)
    res = asm.assemble(scenes, tmp_path / "out", title="测试", burn_subtitles=True, bgm_path=str(tmp_path / "no_such_bgm.mp3"))
    assert res["degraded"] is True and res["ok"] is False and res["method"] == "degraded"
    assert "BGM 文件不存在" in res["note"] and "-stream_loop" not in " ".join(res["commands"][0])
    assert res["commands"] and "ffmpeg" in res["command_text"]
    assert Path(res["srt_path"]).exists() and Path(res["playlist_path"]).exists()
    assert res["playlist"] == [str(tmp_path / "a.mp4")]
    assert "未找到 ffmpeg" in res["note"]
    # 没有可拼片段
    res2 = asm.assemble([], tmp_path / "out2", title="空")
    assert res2["ok"] is False and "还没有生成" in res2["error"]


def test_assemble_no_ffmpeg_from_config_path(tmp_path):
    scenes = [{"video_path": str(tmp_path / "a.mp4"), "duration_s": 5.0, "title": "一"}]
    (tmp_path / "a.mp4").write_bytes(b"x")
    cfg = Config(config_path=tmp_path / "c.json", work_root=str(tmp_path / "w"))
    cfg.set("paths.ffmpeg", str(tmp_path / "no_such_ffmpeg"))
    asm = storyboard.FFmpegAssembler(config=cfg)
    # 显式路径不存在时回退 PATH；沙盒有 ffmpeg 时会是真 ffmpeg（用假 run_fn 验证命令形态）
    called = {}

    def fake_run(cmd, timeout=1800.0):
        called["cmd"] = cmd
        Path(cmd[-1]).write_bytes(b"MP4DATA")
        return {"returncode": 0, "stdout": "", "stderr": ""}

    asm.run_fn = fake_run
    res = asm.assemble(scenes, tmp_path / "out", title="假跑")
    assert called["cmd"][0] == (FFMPEG or "ffmpeg")
    assert res["ok"] is True and res["method"] == "ffmpeg" and Path(res["output_path"]).read_bytes() == b"MP4DATA"


@pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="沙盒没有 ffmpeg/ffprobe")
def test_assemble_real_ffmpeg_xfade_bgm_subtitles(tmp_path):
    clips = []
    for i in range(2):
        p = make_clip(tmp_path / f"c{i}.mp4", seconds=1.6)
        clips.append({"video_path": str(p), "duration_s": 1.6, "fps": 24, "subtitle": f"第{i + 1}句字幕", "title": f"镜{i + 1}"})
    bgm = make_audio(tmp_path / "bgm.wav", 3.0)
    burn = _has_filter("subtitles")
    asm = storyboard.FFmpegAssembler(config=None)
    res = asm.assemble(clips, tmp_path / "final", title="真合成", transition="fade", transition_duration=0.4, bgm_path=str(bgm), bgm_volume=0.2, burn_subtitles=burn, resolution="320x240", fps=24)
    assert res["ok"] is True, res.get("error") or res.get("note")
    out = Path(res["output_path"])
    assert out.exists() and out.stat().st_size > 5000
    probe = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)], capture_output=True, text=True, timeout=30)
    dur = float(json.loads(probe.stdout)["format"]["duration"])
    # 1.6 + 1.6 - 0.4 = 2.8s 左右
    assert 2.2 <= dur <= 3.4, dur
    assert Path(res["srt_path"]).exists() and "第1句字幕" in Path(res["srt_path"]).read_text(encoding="utf-8")


def make_audio(path: Path, seconds: float = 2.0) -> Path:
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return path


# ---------------- API 端到端 ----------------
def test_storyboard_api_end_to_end(tmp_path, cfg):
    ctx = AppContext(cfg)
    fns = FakeRunnerFns(tmp_path / "out")
    ctx.storyboard_runner.image_fn = fns.image
    ctx.storyboard_runner.video_fn = fns.video
    app = create_app(cfg, ctx)
    client = TestClient(app)
    r = client.post("/api/v2/storyboard/split", json={"script": "少女回头。她微笑。", "max_shots": 4})
    assert r.status_code == 200 and r.json()["count"] == 2
    r = client.post("/api/v2/storyboard/projects", json={"title": "API片", "script": "少女回头。她微笑。", "aspect": "16:9"})
    assert r.status_code == 200
    pid = r.json()["id"]
    scenes = r.json()["scenes"]
    # 改词 + 调序
    r = client.put(f"/api/v2/storyboard/projects/{pid}/scenes/{scenes[0]['id']}", json={"prompt": "改过的第一镜", "subtitle": "你好"})
    assert r.status_code == 200 and r.json()["prompt"] == "改过的第一镜"
    r = client.post(f"/api/v2/storyboard/projects/{pid}/reorder", json={"order": [scenes[1]["id"], scenes[0]["id"]]})
    assert r.status_code == 200 and r.json()["scenes"][0]["id"] == scenes[1]["id"]
    # 运行（wait 模式同步返回）
    r = client.post(f"/api/v2/storyboard/projects/{pid}/run", json={"wait": True})
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["status"] == "done"
    p = client.get(f"/api/v2/storyboard/projects/{pid}").json()
    assert all(s["status"] == "done" and s["image_path"] and s["video_path"] for s in p["scenes"])
    # 重抽（wait）
    sid = p["scenes"][0]["id"]
    r = client.post(f"/api/v2/storyboard/projects/{pid}/reroll", json={"scene_id": sid, "wait": True})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert len(fns.image_calls) == 3
    # 合成：假视频不是合法 mp4 → ffmpeg 会失败，但接口要保留命令与错误；用假 run_fn 让它成功
    ctx.storyboard_runner.assembler.run_fn = lambda cmd, timeout=1800.0: (Path(cmd[-1]).parent.mkdir(parents=True, exist_ok=True), Path(cmd[-1]).write_bytes(b"MP4"), {"returncode": 0, "stdout": "", "stderr": ""})[-1]
    r = client.post(f"/api/v2/storyboard/projects/{pid}/assemble")
    assert r.status_code == 200 and r.json()["ok"] is True
    out_path = r.json()["assemble"]["output_path"]
    assert client.get("/api/v2/storyboard/file", params={"path": out_path}).status_code == 200
    assert client.get("/api/v2/storyboard/file", params={"path": "/etc/passwd"}).status_code == 403
    exp = client.get(f"/api/v2/storyboard/projects/{pid}/export")
    assert exp.status_code == 200 and exp.json()["schema"] == storyboard.SCHEMA
    assert client.get("/api/v2/storyboard/projects").json()["items"][0]["id"] == pid
    assert client.delete(f"/api/v2/storyboard/projects/{pid}").json()["ok"] is True
    assert client.get(f"/api/v2/storyboard/projects/{pid}").status_code == 404
