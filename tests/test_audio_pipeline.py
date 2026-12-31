"""v3.0.0 有声成片引擎测试（真实 ffmpeg 9.0 / ffprobe 端到端）。"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app import audio_pipeline as ap
from app import setup_wizard, storyboard
from app.audio_pipeline import AudioBusy, AudioPipeline, AudioRegistry
from app.gpu_mutex import GpuMutex
from app.media_tools import measure_loudness, probe_media

ROOT = Path(__file__).resolve().parent.parent
FF = shutil.which("ffmpeg") or ""
FP = shutil.which("ffprobe") or ""
HELPER = ROOT / "tests" / "helpers" / "fake_tts_cli.py"

pytestmark = pytest.mark.skipif(not (FF and FP), reason="需要真实 ffmpeg/ffprobe")


# ---------------------------------------------------------------- 工具
def make_wav(path: Path, dur: float, freq: int = 440) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}", "-c:a", "pcm_s16le", str(path)],
        check=True,
    )
    return path


def make_video(path: Path, dur: float = 4.0, size: str = "320x240", fps: int = 24, tone: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate={fps}:duration={dur}"]
    if tone:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=300:duration={dur}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if tone:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd += [str(path)]
    subprocess.run(cmd, check=True)
    return path


def silence_events(path: Path) -> list[dict]:
    res = subprocess.run(
        [FF, "-hide_banner", "-nostats", "-i", str(path), "-af", "silencedetect=noise=-45dB:d=0.25", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    out = []
    for line in (res.stderr or "").splitlines():
        m = re.search(r"silence_(start|end): ([\d.]+)", line)
        if m:
            out.append({m.group(1): float(m.group(2))})
    return out


def parse_srt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    out = []
    for block in [b for b in text.split("\n\n") if b.strip()]:
        lines = block.splitlines()
        m = re.match(r"(\d+):(\d+):(\d+),(\d{3}) --> (\d+):(\d+):(\d+),(\d{3})", lines[1])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        out.append({"start": round(start, 3), "end": round(end, 3), "text": "\n".join(lines[2:])})
    return out


def fake_qwen(durations: dict[int, float]):
    """按文本字数返回固定时长的假 Qwen 子进程：写真实 wav，让 ffprobe 去实测。"""

    def runner(cmd, timeout=0):
        req_path = Path(cmd[-1])
        req = json.loads(req_path.read_text(encoding="utf-8"))
        dur = durations.get(len(req["text"]), 1.0)
        make_wav(Path(req["out"]), dur)
        return {"returncode": 0, "stdout": json.dumps({"ok": True, "out": req["out"], "sample_rate": 44100}), "stderr": ""}

    return runner


def project_with_lines(lines: list[tuple[str, float]]) -> dict:
    proj = storyboard.new_project(title="配音测试", script="占位脚本，下面手动改台词", style_id="cinematic", aspect="16:9")
    scenes = []
    for i, (text, dur) in enumerate(lines):
        sc = storyboard.make_scene(text, i, 100001 + i * 1000)
        sc["subtitle"] = text
        sc["duration_s"] = dur
        sc["frames"] = storyboard._frames_for_duration(dur)
        scenes.append(sc)
    proj["scenes"] = scenes
    proj["output"]["transition"] = "none"
    proj["output"]["transition_duration"] = 0.0
    return proj


# ---------------------------------------------------------------- 注册表
def test_tts_status_honest_when_nothing_installed(cfg):
    reg = AudioRegistry(cfg)
    st = reg.tts_status()
    assert [i["id"] for i in st["items"]] == ["qwen3_tts", "kokoro_onnx", "custom_command"]
    assert st["available"] == []
    assert all(i["available"] is False for i in st["items"])
    assert "未安装" in st["note"] or "不会生成" in st["note"]
    # 许可证与显存口径必须写明
    qwen = next(i for i in st["items"] if i["id"] == "qwen3_tts")
    assert qwen["license"] == "Apache-2.0" and "2.8GB" in qwen["vram"]
    music = reg.music_status()
    assert music["available"] == []


def _fake_kokoro_venv(root: Path, *, style: str = "win", with_kokoro: bool = True) -> Path:
    venv = root / "kokoro-venv"
    if style == "win":
        py = venv / "Scripts" / "python.exe"
        sp = venv / "Lib" / "site-packages"
    else:
        py = venv / "bin" / "python"
        sp = venv / "lib" / "python3.11" / "site-packages"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")
    sp.mkdir(parents=True, exist_ok=True)
    if with_kokoro:
        pkg = sp / "kokoro"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
    return venv


def _clear_kokoro_env(monkeypatch):
    for key in (*ap.KOKORO_ENV_PYTHON, *ap.KOKORO_ENV_VENV, *ap.KOKORO_ENV_MODEL_DIR):
        monkeypatch.delenv(key, raising=False)


def test_kokoro_preset_external_venv_detected_and_wizard_not_warn(tmp_path, cfg, monkeypatch):
    _clear_kokoro_env(monkeypatch)
    monkeypatch.setattr(ap, "_current_python_has_kokoro", lambda: False)
    muse = tmp_path / "muse"
    venv = _fake_kokoro_venv(muse, style="win", with_kokoro=True)
    model = muse / "kokoro-model"
    model.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_VENV", str(venv))
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_MODEL_DIR", str(model))

    reg = AudioRegistry(cfg)
    st = reg.tts_status()
    k = next(i for i in st["items"] if i["id"] == "kokoro_onnx")
    assert k["available"] is True
    assert k["source"] == "external_venv" and k["origin"] == "preset_venv"
    assert k["venv_path"] == str(venv)
    assert k["python"] == str(venv / "Scripts" / "python.exe")
    assert k["kokoro_model_dir"] == str(model) and k["model_dir_detected"] is True
    assert st["available"] == ["kokoro_onnx"]

    res = setup_wizard.check(cfg, storage_fn=lambda p: {"kind": "nvme", "detail": ""}, audio_status=st, music_status=reg.music_status())
    step = next(s for s in res["steps"] if s["id"] == "audio")
    assert step["status"] == "ok"
    assert "配音后端 Kokoro 已检测到" in step["detail"]
    assert "独立环境：" + str(venv) in step["detail"]
    assert "模型目录：" + str(model) in step["detail"]
    assert "配乐后端未检测到" in step["detail"]


def test_kokoro_explicit_config_and_env_override(tmp_path, cfg, monkeypatch):
    _clear_kokoro_env(monkeypatch)
    monkeypatch.setattr(ap, "_current_python_has_kokoro", lambda: False)
    preset_venv = _fake_kokoro_venv(tmp_path / "preset", style="win", with_kokoro=True)
    config_venv = _fake_kokoro_venv(tmp_path / "cfg", style="posix", with_kokoro=True)
    env_venv = _fake_kokoro_venv(tmp_path / "env", style="win", with_kokoro=True)
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_VENV", str(preset_venv))
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_MODEL_DIR", str(tmp_path / "no-model-dir"))

    # 显式配置（venv 目录）优先于预设
    cfg.set("audio.kokoro.venv", str(config_venv))
    k = next(i for i in AudioRegistry(cfg).tts_status()["items"] if i["id"] == "kokoro_onnx")
    assert k["available"] is True
    assert k["source"] == "external_venv" and k["origin"] == "explicit_config"
    assert k["venv_path"] == str(config_venv) and k["python"] == str(config_venv / "bin" / "python")

    # 显式配置（audio.kokoro.python 直接给 python 路径）同样优先于预设
    cfg.set("audio.kokoro.venv", "")
    cfg.set("audio.kokoro.python", str(config_venv / "bin" / "python"))
    k_py = next(i for i in AudioRegistry(cfg).tts_status()["items"] if i["id"] == "kokoro_onnx")
    assert k_py["origin"] == "explicit_config" and k_py["venv_path"] == str(config_venv)

    # 环境变量覆盖显式配置
    monkeypatch.setenv("LOWVRAM_KOKORO_VENV", str(env_venv))
    k_env = next(i for i in AudioRegistry(cfg).tts_status()["items"] if i["id"] == "kokoro_onnx")
    assert k_env["source"] == "external_venv" and k_env["origin"] == "env_override"
    assert k_env["venv_path"] == str(env_venv) and k_env["python"] == str(env_venv / "Scripts" / "python.exe")

    # 显式配置的模型目录也能被检出
    cfg.set("audio.kokoro.model_dir", str(tmp_path / "custom-model"))
    (tmp_path / "custom-model").mkdir()
    k_md = next(i for i in AudioRegistry(cfg).tts_status()["items"] if i["id"] == "kokoro_onnx")
    assert k_md["kokoro_model_dir"] == str(tmp_path / "custom-model") and k_md["model_dir_detected"] is True


def test_kokoro_honest_when_no_external_venv_and_main_has_none(tmp_path, cfg, monkeypatch):
    _clear_kokoro_env(monkeypatch)
    monkeypatch.setattr(ap, "_current_python_has_kokoro", lambda: False)
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_VENV", str(tmp_path / "missing-venv"))
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_MODEL_DIR", str(tmp_path / "missing-model"))
    # 预设路径里有目录但没有 kokoro 包 → 仍必须诚实报未检测到
    broken = _fake_kokoro_venv(tmp_path / "broken", style="win", with_kokoro=False)
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_VENV", str(broken))

    reg = AudioRegistry(cfg)
    st = reg.tts_status()
    k = next(i for i in st["items"] if i["id"] == "kokoro_onnx")
    assert k["available"] is False and k["source"] == ""
    assert "未检测到" in k["reason"]
    assert st["available"] == []

    res = setup_wizard.check(cfg, storage_fn=lambda p: {"kind": "nvme", "detail": ""}, audio_status=st, music_status=reg.music_status())
    step = next(s for s in res["steps"] if s["id"] == "audio")
    assert step["status"] == "warn"
    assert "配音后端未检测到" in step["detail"] and "配乐后端未检测到" in step["detail"]


async def test_kokoro_main_venv_fallback_and_synthesize_uses_detected_python(tmp_path, cfg, monkeypatch):
    _clear_kokoro_env(monkeypatch)
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_VENV", str(tmp_path / "missing-venv"))
    monkeypatch.setattr(ap, "KOKORO_V1_1_ZH_MODEL_DIR", str(tmp_path / "missing-model"))
    # 1) 主 venv 兜底（兼容既有行为）
    monkeypatch.setattr(ap, "_current_python_has_kokoro", lambda: True)
    k = next(i for i in AudioRegistry(cfg).tts_status()["items"] if i["id"] == "kokoro_onnx")
    assert k["available"] is True and k["source"] == "main_venv"

    # 2) 命中独立环境时，合成子进程必须使用探测到的 python，而不是空配置
    monkeypatch.setattr(ap, "_current_python_has_kokoro", lambda: False)
    venv = _fake_kokoro_venv(tmp_path / "use", style="win", with_kokoro=True)
    cfg.set("audio.kokoro.venv", str(venv))
    captured: dict = {}

    def runner(cmd, timeout=0):
        captured["cmd"] = list(cmd)
        req = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        make_wav(Path(req["out"]), 0.6)
        return {"returncode": 0, "stdout": json.dumps({"ok": True, "out": req["out"]}), "stderr": ""}

    reg = AudioRegistry(cfg, run_fn=runner)
    res = await reg.synthesize("你好", cfg.data_dir / "k.wav")
    assert res["ok"] is True and res["backend"] == "kokoro_onnx"
    assert captured["cmd"][0] == str(venv / "Scripts" / "python.exe")


async def test_synthesize_without_backend_degrades(cfg):
    reg = AudioRegistry(cfg)
    res = await reg.synthesize("你好", cfg.data_dir / "a.wav")
    assert res["ok"] is False and res["degraded"] is True
    assert "没有可用的本地配音后端" in res["error"]
    assert res["hints"] and "未设置" in res["hints"][0]
    assert not (cfg.data_dir / "a.wav").exists()  # 绝不生成假音频


async def test_qwen_synthesize_measures_real_duration(cfg):
    cfg.set("audio.qwen.python", sys.executable)
    cfg.set("audio.qwen.model", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    reg = AudioRegistry(cfg, run_fn=fake_qwen({2: 1.5, 5: 2.25}))
    assert "qwen3_tts" in reg.tts_status()["available"]
    res = await reg.synthesize("你好", cfg.data_dir / "vo.wav", voice="Serena")
    assert res["ok"] is True and res["backend"] == "qwen3_tts"
    assert res["duration_s"] == pytest.approx(1.5, abs=0.08)
    assert "tts_qwen3.py" in res["command"]


async def test_custom_command_backend(tmp_path, cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    reg = AudioRegistry(cfg)
    assert "custom_command" in reg.tts_status()["available"]
    res = await reg.synthesize("这是一句十个字的测试台词", cfg.data_dir / "cmd.wav")
    assert res["ok"] is True, res
    assert res["duration_s"] > 0.4


# ---------------------------------------------------------------- 配音主流程
async def test_voiceover_aligns_and_writes_srt(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    proj = project_with_lines([("第一镜的台词", 4.0), ("第二镜的台词", 5.0)])
    pipe = AudioPipeline(cfg)
    res = await pipe.voiceover(proj, backend="custom_command")
    assert res["ok"] is True, res
    assert Path(res["voice_path"]).exists()
    info = probe_media(res["voice_path"], ffprobe=FP)
    assert info["has_audio"] is True
    assert info["duration_s"] == pytest.approx(9.0, abs=0.15)  # 4 + 5
    srt = parse_srt(Path(res["srt_path"]))
    assert len(srt) == 2
    assert srt[0]["start"] == pytest.approx(0.0, abs=0.02)
    # 字幕结束时间跟「实测配音时长」走（不是按字数估的），这是 v3 的关键点
    assert srt[0]["end"] == pytest.approx(res["scenes"][0]["audio_duration_s"], abs=0.15)
    assert srt[1]["start"] == pytest.approx(4.0, abs=0.02)
    assert "第二镜" in srt[1]["text"]
    # 第二段配音真的从第 4 秒开始（用静音检测验证 adelay 对齐）
    spans = silence_events(Path(res["voice_path"]))
    ends = [s["end"] for s in spans if "end" in s]
    assert any(abs(e - 4.0) < 0.35 for e in ends), spans


async def test_voiceover_warns_when_line_longer_than_shot(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    proj = project_with_lines([("这一句台词特别特别长需要超过镜头长度才行", 1.0)])
    pipe = AudioPipeline(cfg)
    res = await pipe.voiceover(proj, backend="custom_command")
    assert res["ok"] is True
    assert any("超过镜头" in w for w in res["warnings"])
    assert probe_media(res["voice_path"], ffprobe=FP)["duration_s"] == pytest.approx(1.0, abs=0.12)


async def test_voiceover_goes_through_gpu_mutex(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    calls = []

    async def free_comfy():
        calls.append("free")

    async def sleep(_s):
        return None

    mutex = GpuMutex(free_comfy=free_comfy, free_mb=lambda: 7000.0, required_free_mb=6500, sleep=sleep)
    mutex.current = "image"  # 假装正在生图
    pipe = AudioPipeline(cfg, mutex=mutex)
    res = await pipe.voiceover(project_with_lines([("配音前必须先释放显存", 3.0)]), backend="custom_command")
    assert res["ok"] is True
    assert calls == ["free"]
    assert any("切换音频前" in n for n in res["mutex"])
    assert mutex.current is None  # 跑完立刻释放


async def test_voiceover_mutex_busy_reports_chinese_error(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')

    async def sleep(_s):
        return None

    mutex = GpuMutex(free_comfy=None, stop_comfy=None, free_mb=lambda: 100.0, required_free_mb=6500, timeout_s=2, sleep=sleep)
    mutex.current = "image"
    pipe = AudioPipeline(cfg, mutex=mutex)
    res = await pipe.voiceover(project_with_lines([("显存不够时要说人话", 3.0)]), backend="custom_command")
    assert res["ok"] is False and res["degraded"] is True
    assert "显存不足" in res["reason"]
    assert mutex.current == "image"  # 没抢到就不动占用方


async def test_voiceover_without_lines_or_ffmpeg(cfg):
    proj = project_with_lines([("有台词", 3.0)])
    for sc in proj["scenes"]:
        sc["subtitle"] = ""
    pipe = AudioPipeline(cfg)
    res = await pipe.voiceover(proj)
    assert res["ok"] is False and "没有台词" in res["reason"]

    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    pipe2 = AudioPipeline(cfg)
    pipe2.ffmpeg = ""
    res2 = await pipe2.voiceover(project_with_lines([("有台词", 3.0)]), backend="custom_command")
    assert res2["ok"] is False and "ffmpeg" in res2["reason"]


async def test_voiceover_caches_existing_segments(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    proj = project_with_lines([("缓存这一句", 3.0)])
    pipe = AudioPipeline(cfg)
    first = await pipe.voiceover(proj, backend="custom_command", out_dir=cfg.data_dir / "vo")
    mtime = Path(first["scenes"][0]["audio_path"]).stat().st_mtime
    second = await pipe.voiceover(proj, backend="custom_command", out_dir=cfg.data_dir / "vo")
    assert second["ok"] is True
    assert Path(second["scenes"][0]["audio_path"]).stat().st_mtime == mtime  # 没重跑
    assert second["scenes"][0].get("audio_duration_s")
    # 改了台词就必须重配（缓存键含台词哈希，绝不误用旧音频）
    proj["scenes"][0]["subtitle"] = "换一句完全不同的台词"
    third = await pipe.voiceover(proj, backend="custom_command", out_dir=cfg.data_dir / "vo")
    assert third["ok"] is True
    assert third["scenes"][0]["audio_path"] != first["scenes"][0]["audio_path"]


# ---------------------------------------------------------------- BGM
async def test_bgm_from_local_library(cfg):
    lib = cfg.data_dir / "music"
    make_wav(lib / "片头钢琴.wav", 6.0)
    cfg.set("audio.music_library", str(lib))
    reg = AudioRegistry(cfg)
    st = reg.music_status()
    assert "local_library" in st["available"] and st["library_count"] == 1
    pipe = AudioPipeline(cfg)
    res = await pipe.bgm(prompt="片头", source="local_library", keyword="片头")
    assert res["ok"] is True and res["generated"] is False
    assert res["duration_s"] == pytest.approx(6.0, abs=0.1)


async def test_bgm_without_any_source(cfg):
    pipe = AudioPipeline(cfg)
    res = await pipe.bgm(prompt="calm", source="auto")
    assert res["ok"] is False and res["degraded"] is True
    assert "没有可用的 BGM 来源" in res["error"]


async def test_ace_step_runs_serially_with_fake_runner(cfg):
    root = Path(cfg.work_root) / "ACE-Step-1.5"
    root.mkdir(parents=True, exist_ok=True)
    cfg.set("audio.acestep.python", sys.executable)
    cfg.set("audio.acestep.root", str(root))
    calls = []

    def runner(cmd, timeout=0):
        calls.append(cmd)
        req = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        make_wav(Path(req["out"]), 3.0)
        return {"returncode": 0, "stdout": json.dumps({"ok": True, "out": req["out"], "seed": 7}), "stderr": ""}

    async def sleep(_s):
        return None

    mutex = GpuMutex(free_comfy=None, stop_wangp=None, free_mb=lambda: 9999.0, sleep=sleep)
    mutex.current = "video"
    reg = AudioRegistry(cfg, run_fn=runner)
    assert "ace_step_1_5" in reg.music_status()["available"]
    pipe = AudioPipeline(cfg, mutex=mutex, registry=reg)
    res = await pipe.bgm(prompt="calm guzheng", duration_s=3)
    assert res["ok"] is True, res
    assert "music_acestep.py" in res["command"]
    assert mutex.current is None


# ---------------------------------------------------------------- 合成
async def test_mix_with_loudnorm_real_ffmpeg(cfg):
    video = make_video(Path(cfg.work_root) / "clip.mp4", 4.0)
    voice = make_wav(Path(cfg.work_root) / "voice.wav", 3.0)
    pipe = AudioPipeline(cfg)
    out = cfg.output_dir / "2026-12-30" / "audio" / "有声.mp4"
    res = pipe.mix(video, out, voice_path=str(voice), loudnorm=True)
    assert res["ok"] is True, res
    info = probe_media(out, ffprobe=FP)
    assert info["has_audio"] is True
    assert info["duration_s"] == pytest.approx(4.0, abs=0.25)
    lufs = measure_loudness(out, ffmpeg=FF)
    assert lufs["ok"] is True
    assert -24.0 < lufs["integrated_lufs"] < -8.0  # -16 LUFS 目标（单遍 loudnorm 有容差）


async def test_mix_refuses_same_path_and_missing_file(cfg):
    video = make_video(Path(cfg.work_root) / "clip2.mp4", 1.0)
    pipe = AudioPipeline(cfg)
    same = pipe.mix(video, video)
    assert same["ok"] is False and "绝不覆盖" in same["error"]
    missing = pipe.mix(Path(cfg.work_root) / "nope.mp4", cfg.output_dir / "x.mp4")
    assert missing["ok"] is False and "不存在" in missing["error"]


async def test_mix_with_bgm_and_original_audio(cfg):
    video = make_video(Path(cfg.work_root) / "clip3.mp4", 3.0)
    voice = make_wav(Path(cfg.work_root) / "v3.wav", 2.0)
    bgm = make_wav(Path(cfg.work_root) / "bgm.wav", 2.0, freq=180)
    pipe = AudioPipeline(cfg)
    out = cfg.output_dir / "out3.mp4"
    res = pipe.mix(video, out, voice_path=str(voice), bgm_path=str(bgm), bgm_volume=0.2, keep_original=True, loudnorm=False)
    assert res["ok"] is True, res
    assert "amix=inputs=3" in res["command"]


async def test_produce_end_to_end(cfg):
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    lib = cfg.data_dir / "music2"
    make_wav(lib / "bgm.wav", 12.0)
    cfg.set("audio.music_library", str(lib))
    proj = project_with_lines([("先配音再配乐最后合成", 3.0), ("第二句", 2.0)])
    video = make_video(Path(cfg.work_root) / "produced.mp4", 5.0)
    pipe = AudioPipeline(cfg)
    res = await pipe.produce(proj, video, backend="custom_command", bgm_prompt="bgm", bgm_source="local_library", out_dir=cfg.data_dir / "produce")
    assert res["ok"] is True, res
    assert res["voiceover"]["ok"] is True and res["bgm"]["ok"] is True
    assert Path(res["mix"]["output_path"]).exists()
