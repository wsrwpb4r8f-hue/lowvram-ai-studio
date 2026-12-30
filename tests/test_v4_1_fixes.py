"""v4.1.0 真机 8 项 bug 回归测试（Windows RTX 5070 8GB 实测发现）。

1) 安装器深度合并 + .bak 备份（不覆盖已有 config.local.json，models_root 优先 ComfyUI/models）
2) _resolve_python 严格报错（路径不存在 / 缺 yaml / 缺 torch，绝不静默回退工作台 venv）
3) CLIPLoader.type 跟模型家族走（flux3/flux2）+ flux3 Klein 默认 steps=16
4) is_ref2va 识别 fasth3_omni / fasth3 / omni，首帧写 image_refs + video_prompt_type=I
5) resolve_video_feature_plan 读取 config.video.profile（默认 4）
6) subprocess_env / 安装器 / 启动脚本的缓存与临时目录强制纯 ASCII
7) WanGP 版本探测：wgp.py 常量优先、README 全文取最新（真机 v24.00 不是 v18.19）
8) job error 保留最后 40 行真实 traceback，过滤 nanobind refleaks 页脚噪音
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from app.config import Config, ascii_cache_path
from app.gpu_mutex import GpuMutex
from app.gallery import GalleryStore
from app.jobs import JobManager
from app.preferences import PreferenceStore
from app.processes import ProcessManager, PythonResolutionError, resolve_python_strict
from app.templates import effective_params, get_template, template_model_family
from app.vram import GpuMonitor
from app.wangp_client import (
    WanGPResult,
    build_settings,
    error_tail,
    format_failure_detail,
    is_ref2va_model,
)
from app.wangp_features import detect_wangp_version, parse_wangp_version, resolve_video_feature_plan
from app.workflows import (
    build_flux2_gguf_txt2img,
    build_flux2_img2img,
    build_flux2_txt2img,
    detect_flux_clip_type,
    validate_workflow,
)

ROOT = Path(__file__).resolve().parent.parent
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


# ---------------------------------------------------------------- helpers
def _write_fake_exe(path: Path, exit_code: int = 3) -> Path:
    path.write_text(f"#!/bin/sh\nexit {exit_code}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class _FakeComfyClient:
    def __init__(self, facade):
        self.facade = facade
        self.submitted = []

    async def submit(self, wf):
        self.submitted.append(wf)
        return f"p{len(self.submitted)}"

    async def wait(self, pid, **kw):
        return {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        return f"{subfolder}/{filename}" if subfolder else filename

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class _FakeComfy:
    def __init__(self, choices=None):
        self.client = _FakeComfyClient(self)
        self.ready = 0
        self.freed = 0
        self.choices_map = choices or {
            "CheckpointLoaderSimple": ["sd_xl_base_1.0.safetensors"],
            "UNETLoader": ["flux-2-klein-4b-fp8.safetensors"],
            "CLIPLoader": ["qwen_3_4b.safetensors"],
            "VAELoader": ["flux2-vae.safetensors"],
            "UpscaleModelLoader": ["RealESRGAN_x4plus.pth"],
        }

    async def is_alive(self):
        return True

    async def ensure_ready(self):
        self.ready += 1

    async def free(self):
        self.freed += 1

    async def stop_if_owned(self):
        return False

    async def restart_with_reserve(self, g):
        return False

    async def choices(self, node_cls, field):
        return self.choices_map.get(node_cls, [])


class _FakeWangPClient:
    def __init__(self, facade):
        self.facade = facade

    async def run(self, settings, out_dir, **kw):
        self.facade.calls.append({"settings": dict(settings), "kw": kw})
        if self.facade.fail_result is not None:
            return self.facade.fail_result
        p = Path(out_dir) / "video_0001.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKEVIDEO")
        return WanGPResult(True, 0, output_files=[str(p)], duration_s=0.01, log_lines=["Video saved"])


class _FakeWangP:
    def __init__(self):
        self.calls = []
        self.fail_result = None

    def available(self):
        return True

    def client(self):
        return _FakeWangPClient(self)


def _no_gpu():
    def runner(cmd, **kw):
        raise FileNotFoundError()

    return GpuMonitor(runner=runner)


def _jobmanager(cfg, comfy=None, wangp=None):
    comfy = comfy or _FakeComfy()
    wangp = wangp or _FakeWangP()
    jm = JobManager(
        cfg,
        comfy,
        wangp,
        GpuMutex(),
        PreferenceStore(cfg.data_dir),
        GalleryStore(cfg.output_dir, cfg.data_dir),
        _no_gpu(),
    )
    return jm, comfy, wangp


async def _wait(jm, job, timeout=8.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.02)
    return job


# ================================================================
# 1) 安装器深度合并 & .bak 备份 & models_root 探测
# ================================================================
def test_installer_write_config_deep_merges_and_backs_up(tmp_path):
    from installer import install_core

    work_root = tmp_path / "低显存AI工作台"
    work_root.mkdir()
    cfg_path = work_root / "config.local.json"
    existing = {
        "version": 1,
        "work_root": str(work_root),
        "comfyui": {
            "path": r"E:\AI\ComfyUI\ComfyUI_windows_portable\ComfyUI",
            "python": r"E:\AI\ComfyUI\ComfyUI_windows_portable\python_embeded\python.exe",
            "model_files": {
                "flux_klein_unet": "flux3-image-klein-int8-convrot.safetensors",
                "flux_klein_clip": "qwen3vl_4b_int8_convrot.safetensors",
            },
        },
        "wangp": {"path": r"E:\AI\WanGP", "python": r"E:\AI\WanGP\env_venv\Scripts\python.exe"},
        "paths": {
            "models_root": r"E:\AI\ComfyUI\ComfyUI_windows_portable\ComfyUI\models",
            "ffmpeg": r"E:\低显存AI工作台\tools\ffmpeg\bin\ffmpeg.exe",
            "ffprobe": r"E:\低显存AI工作台\tools\ffmpeg\bin\ffprobe.exe",
            "cache_root": r"E:\低显存AI工作台\缓存",
        },
        "video": {"model_type": "minimax_h3_fasth3_omni", "profile": "4", "steps": 8},
    }
    cfg_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    # 探测到的 ComfyUI 目录里自带 python（如果安装器乱覆盖就会把 python 改坏）
    detected_comfy = tmp_path / "detected" / "ComfyUI"
    (detected_comfy / "python_embeded").mkdir(parents=True)
    _write_fake_exe(detected_comfy / "python_embeded" / "python.exe")
    detected_wangp = tmp_path / "detected" / "WanGP"
    detected_wangp.mkdir()

    res = install_core.write_config(str(work_root), str(detected_comfy), str(detected_wangp))

    # 备份存在：同目录 .bak + 备份目录时间戳 .bak
    assert (work_root / "config.local.json.bak").exists()
    assert list((work_root / "备份").glob("config.local.json.*.bak"))
    assert res["config_path"] == str(cfg_path)

    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    # 用户已有值全部保留（绝不被探测结果/默认值覆盖）
    assert data["comfyui"]["path"] == existing["comfyui"]["path"]
    assert data["comfyui"]["python"] == existing["comfyui"]["python"]
    assert data["comfyui"]["model_files"]["flux_klein_unet"] == "flux3-image-klein-int8-convrot.safetensors"
    assert data["comfyui"]["model_files"]["flux_klein_clip"] == "qwen3vl_4b_int8_convrot.safetensors"
    assert data["wangp"]["path"] == existing["wangp"]["path"]
    assert data["wangp"]["python"] == existing["wangp"]["python"]
    assert data["paths"]["models_root"] == existing["paths"]["models_root"]
    assert data["paths"]["ffmpeg"] == existing["paths"]["ffmpeg"]
    assert data["paths"]["ffprobe"] == existing["paths"]["ffprobe"]
    assert data["paths"]["cache_root"] == existing["paths"]["cache_root"]
    assert data["video"]["model_type"] == "minimax_h3_fasth3_omni"
    assert data["video"]["profile"] == "4" and data["video"]["steps"] == 8
    # 缺失的默认键被深度合并补上
    assert data["comfyui"]["model_files"]["upscale_model"] == "RealESRGAN_x4plus.pth"
    assert data["comfyui"]["model_files"]["sdxl_checkpoint"] == ""
    assert data["video"]["fps"] == 24 and data["video"]["frames"] == 124
    assert data["network"]["hf_mirror"] == "https://hf-mirror.com"
    assert data["paths"]["output_dir"]

    # 备份文件内容就是原始用户配置
    bak = json.loads((work_root / "config.local.json.bak").read_text(encoding="utf-8"))
    assert bak == existing


def test_installer_fresh_models_root_prefers_comfy_models_and_ascii_cache(tmp_path):
    from installer import install_core

    work_root = tmp_path / "低显存AI工作台"
    work_root.mkdir()
    comfy = tmp_path / "ComfyUI"
    (comfy / "models").mkdir(parents=True)
    (comfy / "main.py").write_text("x", encoding="utf-8")
    wangp = tmp_path / "WanGP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text("x", encoding="utf-8")

    res = install_core.write_config(str(work_root), str(comfy), str(wangp))
    data = json.loads((work_root / "config.local.json").read_text(encoding="utf-8"))
    assert data["paths"]["models_root"] == str(comfy / "models")
    assert str(res["cache_root"]).isascii()
    assert data["paths"]["cache_root"].isascii()
    assert data["paths"]["temp_dir"].isascii()
    # 全新安装没有旧配置时不应产生 .bak
    assert not (work_root / "config.local.json.bak").exists()


# ================================================================
# 2) _resolve_python 严格失败
# ================================================================
def test_resolve_python_strict_missing_explicit_path(tmp_path, cfg):
    missing = str(tmp_path / "nope" / "python.exe")
    with pytest.raises(PythonResolutionError) as ei:
        resolve_python_strict(missing, str(tmp_path / "ComfyUI"), role="comfyui")
    msg = str(ei.value)
    assert missing in msg and "不存在" in msg and "comfyui.python" in msg
    # WanGP 同理
    with pytest.raises(PythonResolutionError) as ej:
        resolve_python_strict(missing, str(tmp_path / "WanGP"), role="wangp")
    assert missing in str(ej.value) and "wangp.python" in str(ej.value)

    # ProcessManager.start("comfyui") 要把错误写进 last_error，而不是静默回退
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("print('x')", encoding="utf-8")
    cfg.set("comfyui.path", str(comfy))
    cfg.set("comfyui.python", missing)
    spawned = []
    pm = ProcessManager(cfg, tmp_path / "logs", popen_factory=lambda cmd, **kw: spawned.append(cmd), port_checker=lambda h, p: False)
    st = pm.start("comfyui")
    assert spawned == []
    assert st["state"] == "error"
    assert missing in st["last_error"] and "yaml" not in st["last_error"]


def test_resolve_python_strict_missing_module_and_no_fallback(tmp_path, cfg):
    fake = _write_fake_exe(tmp_path / "fake_python.exe", exit_code=3)
    with pytest.raises(PythonResolutionError) as ei:
        resolve_python_strict(str(fake), str(tmp_path / "ComfyUI"), role="comfyui")
    msg = str(ei.value)
    assert str(fake) in msg and "yaml" in msg and "缺少必需模块" in msg

    with pytest.raises(PythonResolutionError) as ej:
        resolve_python_strict(str(fake), str(tmp_path / "WanGP"), role="wangp")
    assert str(fake) in str(ej.value) and "torch" in str(ej.value)

    # 未配置显式 python、目录里也没有自带 python → 报错，绝不回退到工作台 venv
    empty_comfy = tmp_path / "EmptyComfy"
    empty_comfy.mkdir()
    with pytest.raises(PythonResolutionError) as ek:
        resolve_python_strict("", str(empty_comfy), role="comfyui")
    assert "没找到自带的 python" in str(ek.value) and "不会静默回退" in str(ek.value)

    # 沙盒 python 有 yaml：显式配置合法时正常返回
    assert resolve_python_strict(sys.executable, str(empty_comfy), role="comfyui") == sys.executable


def test_resolve_python_auto_detects_portable_and_env_venv(tmp_path):
    base = tmp_path / "ComfyUI_windows_portable"
    comfy = base / "ComfyUI"
    comfy.mkdir(parents=True)
    py = base / "python_embeded" / "python.exe"
    py.parent.mkdir()
    _write_fake_exe(py, exit_code=0)
    assert resolve_python_strict("", str(comfy), role="comfyui") == str(py)

    wangp = tmp_path / "WanGP"
    (wangp / "env_venv" / "Scripts").mkdir(parents=True)
    wpy = wangp / "env_venv" / "Scripts" / "python.exe"
    _write_fake_exe(wpy, exit_code=0)
    assert resolve_python_strict("", str(wangp), role="wangp") == str(wpy)


# ================================================================
# 3) CLIPLoader type 跟模型家族 + flux3 默认 16 步
# ================================================================
def test_clip_loader_type_follows_model_family_and_flux3_steps():
    assert detect_flux_clip_type("flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors") == "flux3"
    assert detect_flux_clip_type("flux-2-klein-4b-fp8.safetensors", "qwen_3_4b.safetensors") == "flux2"
    assert detect_flux_clip_type("anything.safetensors", "qwen3vl_4b.safetensors") == "flux3"

    wf3 = build_flux2_txt2img(
        unet="flux3-image-klein-int8-convrot.safetensors",
        clip="qwen3vl_4b_int8_convrot.safetensors",
        vae="flux2-vae.safetensors",
        prompt="a photo",
        width=1024,
        height=1024,
        seed=1,
        cfg=1.0,
    )
    validate_workflow(wf3)
    cl3 = [n for n in wf3.values() if n["class_type"] == "CLIPLoader"][0]
    ks3 = [n for n in wf3.values() if n["class_type"] == "KSampler"][0]
    assert cl3["inputs"]["type"] == "flux3"
    assert ks3["inputs"]["steps"] == 16  # flux3 Klein 推荐默认 16 步

    wf2 = build_flux2_txt2img(
        unet="flux-2-klein-4b-fp8.safetensors",
        clip="qwen_3_4b.safetensors",
        vae="flux2-vae.safetensors",
        prompt="a photo",
        width=1024,
        height=1024,
        seed=1,
        cfg=1.0,
    )
    cl2 = [n for n in wf2.values() if n["class_type"] == "CLIPLoader"][0]
    ks2 = [n for n in wf2.values() if n["class_type"] == "KSampler"][0]
    assert cl2["inputs"]["type"] == "flux2" and ks2["inputs"]["steps"] == 4

    i2i = build_flux2_img2img(
        unet="flux3-image-klein-int8-convrot.safetensors",
        clip="qwen3vl_4b_int8_convrot.safetensors",
        vae="flux2-vae.safetensors",
        image_name="in.png",
        prompt="p",
        seed=1,
    )
    assert [n for n in i2i.values() if n["class_type"] == "CLIPLoader"][0]["inputs"]["type"] == "flux3"

    gguf = build_flux2_gguf_txt2img(
        unet_gguf="flux3-klein-q4.gguf",
        clip="qwen3vl_4b_int8_convrot.safetensors",
        vae="flux2-vae.safetensors",
        prompt="p",
        width=1024,
        height=1024,
        seed=1,
    )
    assert [n for n in gguf.values() if n["class_type"] == "CLIPLoader"][0]["inputs"]["type"] == "flux3"
    assert [n for n in gguf.values() if n["class_type"] == "KSampler"][0]["inputs"]["steps"] == 16


def test_template_family_default_steps_and_configurable(cfg):
    t = get_template("realistic")
    # 默认（flux2 4B 名牌）仍是 4 步
    assert effective_params(t, family=None)["steps"] == 4
    assert effective_params(t, family="flux2")["steps"] == 4
    # flux3 家族推荐默认 16 步
    assert effective_params(t, family="flux3")["steps"] == 16
    # 用户手动覆盖 / 偏好记忆仍然优先（可配置）
    assert effective_params(t, preferred={"steps": 6}, family="flux3")["steps"] == 6
    assert effective_params(t, overrides={"steps": 10}, family="flux3")["steps"] == 10

    # 配置里的模型文件名决定家族
    cfg.set("comfyui.model_files.flux_klein_unet", "flux3-image-klein-int8-convrot.safetensors")
    cfg.set("comfyui.model_files.flux_klein_clip", "qwen3vl_4b_int8_convrot.safetensors")
    assert template_model_family(t, cfg) == "flux3"
    cfg.set("comfyui.model_files.flux_klein_unet", "flux-2-klein-4b-fp8.safetensors")
    cfg.set("comfyui.model_files.flux_klein_clip", "qwen_3_4b.safetensors")
    assert template_model_family(t, cfg) == "flux2"


async def test_image_job_flux3_uses_flux3_clip_and_16_steps(cfg):
    cfg.set("comfyui.model_files.flux_klein_unet", "flux3-image-klein-int8-convrot.safetensors")
    cfg.set("comfyui.model_files.flux_klein_clip", "qwen3vl_4b_int8_convrot.safetensors")
    comfy = _FakeComfy(
        choices={
            "UNETLoader": ["flux3-image-klein-int8-convrot.safetensors"],
            "CLIPLoader": ["qwen3vl_4b_int8_convrot.safetensors"],
            "VAELoader": ["flux2-vae.safetensors"],
            "UpscaleModelLoader": ["RealESRGAN_x4plus.pth"],
        }
    )
    jm, _, _ = _jobmanager(cfg, comfy=comfy)
    job = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "aspect": "1:1", "seed": 7})
    await _wait(jm, job)
    assert job.status == "done", job.error
    wf = comfy.client.submitted[0]
    cl = [n for n in wf.values() if n["class_type"] == "CLIPLoader"][0]
    ks = [n for n in wf.values() if n["class_type"] == "KSampler"][0]
    assert cl["inputs"]["type"] == "flux3"
    assert ks["inputs"]["steps"] == 16
    # 用户显式指定步数仍然生效
    job2 = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "aspect": "1:1", "seed": 8, "steps": 8})
    await _wait(jm, job2)
    assert job2.status == "done", job2.error
    wf2 = comfy.client.submitted[-1]
    assert [n for n in wf2.values() if n["class_type"] == "KSampler"][0]["inputs"]["steps"] == 8


# ================================================================
# 4) is_ref2va 识别 fasth3_omni / omni
# ================================================================
def test_is_ref2va_model_matches_omni_family():
    for name in (
        "minimax_h3_fasth3_omni",
        "MiniMax-H3-FastH3-Omni",
        "minimax_h3_ref2va_pruned",
        "some_OMNI_model",
        "minimax_h3_fasth3",
    ):
        assert is_ref2va_model(name) is True, name
    assert is_ref2va_model("minimax_h3_fl2va_pruned") is False
    assert is_ref2va_model("") is False
    assert is_ref2va_model(None) is False


def test_build_settings_omni_first_frame_writes_image_refs(tmp_path):
    img = tmp_path / "first.png"
    img.write_bytes(b"x")
    s = build_settings("a cat", model_type="minimax_h3_fasth3_omni", image_path=str(img))
    assert s["image_refs"] == [str(img.resolve())]
    assert s["video_prompt_type"] == "I"
    # 首帧信息也保留（兼容不需要 refs 的路径）
    assert s["image_prompt_type"] == "S" and s["image_start"] == str(img.resolve())

    # 老 FL2VA 模型维持原样（不写 image_refs）
    s_old = build_settings("a cat", model_type="minimax_h3_fl2va_pruned", image_path=str(img))
    assert "image_refs" not in s_old and s_old["image_prompt_type"] == "S"
    assert "video_prompt_type" not in s_old

    # 显式 video_prompt_type 仍然优先
    s_ki = build_settings("p", model_type="minimax_h3_fasth3_omni", image_path=str(img), video_prompt_type="KI")
    assert s_ki["video_prompt_type"] == "KI"


async def test_video_job_omni_i2v_passes_image_refs(cfg, tmp_path):
    jm, _, wangp = _jobmanager(cfg)
    b64 = base64.b64encode(PNG).decode()
    job = jm.submit_video(
        {
            "prompt": "a cat runs",
            "mode": "i2v",
            "image_b64": b64,
            "model_type": "minimax_h3_fasth3_omni",
            "resolution": "640x384",
            "frames": 81,
            "steps": 4,
            "seed": 3,
            "profile": "4",
        }
    )
    await _wait(jm, job)
    assert job.status == "done", job.error
    s = wangp.calls[0]["settings"]
    assert s["image_refs"] and s["image_refs"][0].endswith("i2v_" + job.id + ".png")
    assert s["video_prompt_type"] == "I"
    # 参考图上传框同样识别 omni
    job2 = jm.submit_video(
        {
            "prompt": "p",
            "mode": "t2v",
            "ref_images_b64": [b64],
            "model_type": "minimax_h3_fasth3_omni",
            "resolution": "640x384",
            "frames": 81,
            "steps": 4,
            "seed": 4,
            "profile": "4",
        }
    )
    await _wait(jm, job2)
    assert job2.status == "done", job2.error
    s2 = wangp.calls[-1]["settings"]
    assert s2.get("image_refs") and s2["video_prompt_type"] == "I"


# ================================================================
# 5) resolve_video_feature_plan 读取 config.video.profile
# ================================================================
def test_feature_plan_reads_config_video_profile():
    ver = {"version": "24.00", "known": True}
    assert resolve_video_feature_plan({}, ver)["profile"] == "4"  # 默认 4
    assert resolve_video_feature_plan({}, ver, config_profile="4")["profile"] == "4"
    assert resolve_video_feature_plan({}, ver, config_profile="4.5")["profile"] == "4.5"
    assert resolve_video_feature_plan({}, ver, config_profile="9")["profile"] == "4"
    assert resolve_video_feature_plan({}, ver, config_profile="")["profile"] == "4"
    # 请求里显式 profile 优先
    assert resolve_video_feature_plan({"profile": "5"}, ver, config_profile="4")["profile"] == "5"


async def test_video_job_passes_profile_from_config(cfg):
    cfg.set("video.profile", "4")
    jm, _, wangp = _jobmanager(cfg)
    job = jm.submit_video({"prompt": "a cat runs", "mode": "t2v", "resolution": "640x384", "frames": 81, "steps": 4, "seed": 5})
    await _wait(jm, job)
    assert job.status == "done", job.error
    assert wangp.calls[0]["kw"]["profile"] == "4"
    assert job.params["feature_plan"]["profile"] == "4"


# ================================================================
# 6) 非 ASCII 缓存/临时路径 → 纯 ASCII
# ================================================================
def test_ascii_cache_path_helper_and_windows_drive():
    assert ascii_cache_path("E:\\低显存AI工作台\\缓存", "cache") == "E:\\lowvram-studio\\cache"
    assert ascii_cache_path("E:\\低显存AI工作台\\缓存", "temp") == "E:\\lowvram-studio\\temp"
    assert ascii_cache_path("E:\\lowvram-studio\\cache", "cache") == "E:\\lowvram-studio\\cache"
    assert ascii_cache_path("/opt/中文/cache", "cache").isascii()


def test_subprocess_env_forces_ascii_triton_and_torchinductor(cfg, tmp_path):
    cfg.set("paths.cache_root", str(tmp_path / "中文缓存"))
    cfg.set("paths.temp_dir", str(tmp_path / "中文临时"))
    env = cfg.subprocess_env(base={"PATH": "/usr/bin"})
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "HF_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "TORCH_HOME", "GRADIO_TEMP_DIR", "TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR", "npm_config_cache"):
        assert env[key].isascii(), f"{key} 仍含非 ASCII：{env[key]!r}"
        assert "中文" not in env[key]
    assert env["TRITON_CACHE_DIR"].endswith("triton")
    assert env["TORCHINDUCTOR_CACHE_DIR"].endswith("torchinductor")
    assert Path(env["TRITON_CACHE_DIR"]).is_dir()
    # 仍然留在原来的可写目录树里（只是换了纯英文子目录）
    assert str(tmp_path) in env["TRITON_CACHE_DIR"]
    assert env["PATH"] == "/usr/bin"


def test_installer_env_map_and_launcher_use_ascii_cache():
    from installer import install_core

    env = install_core.build_env_map("E:\\低显存AI工作台")
    assert install_core.check_env_not_on_c(env) == []
    for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TEMP", "TMP", "HF_HOME", "GRADIO_TEMP_DIR", "TMPDIR", "TMP"):
        assert env[k].isascii(), f"{k}={env[k]!r}"
    assert env["TRITON_CACHE_DIR"] == "E:\\lowvram-studio\\cache\\triton"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "E:\\lowvram-studio\\cache\\torchinductor"
    assert env["TEMP"] == "E:\\lowvram-studio\\temp" and env["TMP"] == "E:\\lowvram-studio\\temp"

    launch = (ROOT / "启动_低显存AI工作台.bat").read_text(encoding="utf-8")
    assert "lowvram-studio\\cache" in launch and "lowvram-studio\\temp" in launch
    assert "%WORK_ROOT%\\缓存" not in launch and "%WORK_ROOT%\\临时" not in launch


# ================================================================
# 7) WanGP 版本探测（v24.00 不是 v18.19）
# ================================================================
def test_parse_wangp_version_full_readme_not_truncated():
    # 模拟真机 README：前面 >6000 字的介绍/目录，然后才是 Latest Updates 的版本标题
    intro = "# WanGP\n" + ("intro filler line\n" * 500)
    readme = intro + "## 24th of December 2026: WanGP v24.00 - Goodies Time !\n\n- stuff\n\n## 18h of October 2026: WanGP v18.19 - Older\n"
    assert len(intro) > 6000
    assert parse_wangp_version(readme) == "24.00"
    # 多个新旧条目取最高版本，而不是第一个旧条目
    mixed = "WanGP v18.19 somewhere\n## 27th of December 2026: WanGP v24.10 - Leftovers\n## 24th of December 2026: WanGP v24.00\n"
    assert parse_wangp_version(mixed) == "24.10"
    assert parse_wangp_version('WanGP_version = "24.00"\n# welcome\n') == "24.00"
    assert parse_wangp_version("no version here") == ""


def test_detect_wangp_version_prefers_wgp_constant_and_full_readme(tmp_path):
    # 真机：wgp.py 常量 WanGP_version = "24.00"，CHANGELOG 顶部还停在 18.19
    d = tmp_path / "WanGP"
    d.mkdir()
    (d / "wgp.py").write_text('import sys\nWanGP_version = "24.00"\n_welcome_message = f" WanGP v{WanGP_version} "\n', encoding="utf-8")
    (d / "docs").mkdir()
    (d / "docs" / "CHANGELOG.md").write_text("# Changelog\n## 18h of October 2026: WanGP v18.19 - More Drama\n", encoding="utf-8")
    (d / "README.md").write_text(("# WanGP\n" + "filler\n" * 500) + "## 24th of December 2026: WanGP v24.00 - Goodies Time !\n", encoding="utf-8")
    info = detect_wangp_version(d)
    assert info["known"] is True and info["version"] == "24.00" and info["source"] == "wgp.py"

    # 没有 wgp.py：README 全文优先于过时的 CHANGELOG
    d2 = tmp_path / "WanGP2"
    (d2 / "docs").mkdir(parents=True)
    (d2 / "README.md").write_text(("# WanGP\n" + "filler\n" * 500) + "## 24th of December 2026: WanGP v24.00 - Goodies Time !\n", encoding="utf-8")
    (d2 / "docs" / "CHANGELOG.md").write_text("# Changelog\n## 18h of October 2026: WanGP v18.19 - Older\n", encoding="utf-8")
    info2 = detect_wangp_version(d2)
    assert info2["known"] is True and info2["version"] == "24.00" and info2["source"] == "README.md"


# ================================================================
# 8) job error 保留最后 40 行有意义 traceback，过滤 nanobind 噪音
# ================================================================
def test_error_tail_keeps_last_40_lines_and_filters_nanobind():
    lines = ["Traceback (most recent call last):"] + [f"  File \"x.py\", line {i}: boom" for i in range(60)]
    lines += ["UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb5 in position 42: invalid start byte"]
    lines += ["", "   ", "See https://nanobind.readthedocs.io/en/latest/refleaks.html"]
    tail = error_tail(lines, max_lines=40, max_chars=4000)
    assert "nanobind.readthedocs.io" not in tail
    assert "UnicodeDecodeError" in tail
    assert len(tail.splitlines()) <= 40
    assert "line 0" not in tail and "line 59" in tail

    # 超长输出也要封顶 ≤4000 字符
    huge = [("x" * 300) + f" #{i}" for i in range(200)]
    t2 = error_tail(huge, max_lines=40, max_chars=4000)
    assert len(t2) <= 4000 and t2.endswith("#199")

    detail = format_failure_detail(lines)
    assert "UnicodeDecodeError" in detail and "nanobind.readthedocs.io" not in detail
    # 短 traceback：关键行 + 完整末尾（含 Traceback 头）都在
    short = ["Traceback (most recent call last):", '  File "wgp.py", line 1', "ValueError: bad"]
    detail2 = format_failure_detail(short)
    assert "Traceback" in detail2 and "ValueError: bad" in detail2


async def test_video_job_error_carries_traceback_tail(cfg):
    jm, _, wangp = _jobmanager(cfg)
    wangp.fail_result = WanGPResult(
        False,
        1,
        error="See https://nanobind.readthedocs.io/en/latest/refleaks.html",
        log_lines=[
            "[INFO] Loading MiniMax H3 FASth3 Omni...",
            "Traceback (most recent call last):",
            '  File "E:\\AI\\WanGP\\wgp.py", line 1234, in <module>',
            "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xb5 in position 42",
            "See https://nanobind.readthedocs.io/en/latest/refleaks.html",
        ],
    )
    job = jm.submit_video({"prompt": "a cat", "mode": "t2v", "resolution": "640x384", "frames": 81, "steps": 4, "seed": 1, "profile": "4"})
    await _wait(jm, job)
    assert job.status == "failed"
    assert "UnicodeDecodeError" in job.error and "Traceback" in job.error
    assert "wgp.py" in job.error
    # 不能只剩 nanobind 那一行
    assert job.error.strip() != "See https://nanobind.readthedocs.io/en/latest/refleaks.html"


async def test_wangp_client_real_subprocess_failure_detail(tmp_path, cfg):
    from app.wangp_client import WangPClient

    d = tmp_path / "WanGP"
    d.mkdir()
    (d / "wgp.py").write_text(
        "import sys\n"
        "print('loading model...')\n"
        "print('Traceback (most recent call last):', file=sys.stderr)\n"
        "print('UnicodeDecodeError: utf-8 codec can not decode byte 0xb5', file=sys.stderr)\n"
        "print('See https://nanobind.readthedocs.io/en/latest/refleaks.html', file=sys.stderr)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    client = WangPClient(str(d), sys.executable, env=cfg.subprocess_env())
    res = await client.run(build_settings("x"), tmp_path / "out", work_temp_dir=tmp_path / "tmp", timeout=30)
    assert res.success is False
    assert "UnicodeDecodeError" in res.error and "Traceback" in res.error
    assert "nanobind.readthedocs.io" not in res.error
