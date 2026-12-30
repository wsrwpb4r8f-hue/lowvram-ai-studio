import asyncio
import base64
import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app.comfy_client import ComfyError, ComfyOOMError
from app.config import Config
from app.gpu_mutex import GpuMutex
from app.gallery import GalleryStore
from app.jobs import JobManager
from app.preferences import PreferenceStore
from app.server import AppContext, create_app
from app.vram import GpuMonitor
from app.wangp_client import WanGPResult

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


class FakeComfyClient:
    def __init__(self, facade):
        self.facade = facade
        self.submitted = []
        self.uploads = []

    async def submit(self, wf):
        self.submitted.append(wf)
        return f"p{len(self.submitted)}"

    async def wait(self, pid, **kw):
        self.facade.waits.append(pid)
        if self.facade.oom_times > 0:
            self.facade.oom_times -= 1
            raise ComfyOOMError("CUDA out of memory. Tried to allocate 1 GiB")
        if self.facade.fail_msg:
            raise ComfyError(self.facade.fail_msg)
        return {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        self.uploads.append(filename)
        return f"{subfolder}/{filename}" if subfolder else filename

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class FakeComfy:
    def __init__(self):
        self.client = FakeComfyClient(self)
        self.oom_times = 0
        self.fail_msg = ""
        self.waits = []
        self.ready = 0
        self.freed = 0
        self.choices_map = {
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


class FakeWangPClient:
    def __init__(self, facade):
        self.facade = facade

    async def run(self, settings, out_dir, **kw):
        self.facade.settings_seen.append(dict(settings))
        self.facade.low_vram_levels.append(kw.get("low_vram_level"))
        if self.facade.oom_times > 0:
            self.facade.oom_times -= 1
            return WanGPResult(False, 1, oom=True, error="CUDA out of memory", log_lines=["CUDA out of memory"])
        from pathlib import Path

        p = Path(out_dir) / "video_0001.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKEVIDEO")
        return WanGPResult(True, 0, output_files=[str(p)], duration_s=0.05, log_lines=["Video saved"])


class FakeWangP:
    def __init__(self):
        self.available_flag = True
        self.oom_times = 0
        self.settings_seen = []
        self.low_vram_levels = []

    def available(self):
        return self.available_flag

    def client(self):
        return FakeWangPClient(self)


def no_gpu():
    def runner(cmd, **kw):
        raise FileNotFoundError()

    return GpuMonitor(runner=runner)


def build_jobs(cfg):
    comfy, wangp = FakeComfy(), FakeWangP()
    jm = JobManager(cfg, comfy, wangp, GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), no_gpu())
    return jm, comfy, wangp


async def wait_job(jm, job, timeout=5.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.02)
    return job


async def test_image_txt2img_realistic_flux2(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    job = jm.submit_image({"template_id": "realistic", "prompt": "一位少女，柔和光", "aspect": "2:3", "seed": 123})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    assert job.result["items"] and job.result["items"][0]["path"].endswith(".png")
    wf = comfy.client.submitted[0]
    assert any(n["class_type"] == "UNETLoader" for n in wf.values())
    cl = [n for n in wf.values() if n["class_type"] == "CLIPLoader"][0]
    assert cl["inputs"]["clip_name"] == "qwen_3_4b.safetensors" and cl["inputs"]["type"] == "flux2"
    assert job.params["seed"] == 123
    assert "young girl" in job.params["prompt"] and "soft lighting" in job.params["prompt"]
    # 归档：E:\成品\YYYY-MM-DD\image + .json
    p = job.result["items"][0]["path"]
    assert "/image/" in p.replace("\\", "/")
    meta = json.loads(open(p + ".json", encoding="utf-8").read())
    assert meta["seed"] == 123 and meta["style_id"] == "realistic" and meta["unverified"] is True
    assert job.result["stats"]["count"] == 1  # 只统计本机跑过的记录


async def test_image_oom_retry_three_step_changes(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    comfy.oom_times = 3
    comfy.choices_map["CheckpointLoaderSimple"] = ["sd_xl_base_1.0.safetensors"]
    job = jm.submit_image({"template_id": "realistic", "prompt": "1girl", "seed": 5})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    assert comfy.oom_times == 0
    assert len(comfy.client.submitted) == 4
    assert len(job.attempts) == 4
    assert any("第 1 次重试" in c for c in job.changes)
    assert any("第 2 次重试" in c for c in job.changes)
    assert any("第 3 次重试" in c for c in job.changes)
    meta = json.loads(open(job.result["items"][0]["path"] + ".json", encoding="utf-8").read())
    assert meta["params"]["low_vram"] is True
    assert meta["params"]["width"] == 496 and meta["params"]["height"] == 728
    assert meta["params"]["steps"] == 4  # flux2 klein 4 步已在下限，不再降步数
    # 第二次提交的工作流使用了分块 VAE
    wf2 = comfy.client.submitted[1]
    assert any(n["class_type"] == "VAEDecodeTiled" for n in wf2.values())
    assert comfy.freed >= 3


async def test_image_ab_test_and_preference_memory(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    job = jm.submit_image({"template_id": "ecommerce", "prompt": "a perfume bottle", "aspect": "1:1", "ab_test": True, "seed": 11})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    cands = job.result["candidates"]
    assert len(cands) == 2 and cands[0]["label"] == "A" and cands[1]["label"] == "B"
    assert cands[1]["params"]["steps"] == cands[0]["params"]["steps"] + 2
    # 用户选 B → 记住偏好
    jm.prefs.record_ab_choice("ecommerce", [{"params": c["params"]} for c in cands], 1)
    assert jm.prefs.get_preferred("ecommerce")["steps"] == 6
    # 下次该风格默认用 B 组参数
    job2 = jm.submit_image({"template_id": "ecommerce", "prompt": "a watch", "aspect": "1:1", "seed": 12})
    await wait_job(jm, job2)
    assert job2.status == "done"
    assert job2.params["params"]["steps"] == 6


async def test_image_img2img_upload(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    b64 = "data:image/png;base64," + base64.b64encode(PNG).decode()
    job = jm.submit_image({"template_id": "guofeng", "mode": "img2img", "prompt": "ink wash", "image_b64": b64, "denoise": 0.5})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    assert comfy.client.uploads and comfy.client.uploads[0].startswith("lvstudio_in_")
    wf = comfy.client.submitted[0]
    assert any(n["class_type"] == "VAEEncode" for n in wf.values())


async def test_image_auto_upscale(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    job = jm.submit_image({"template_id": "ecommerce", "prompt": "shoes", "auto_upscale": True, "seed": 3})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    assert len(comfy.client.submitted) == 2
    assert any(n["class_type"] == "ImageUpscaleWithModel" for n in comfy.client.submitted[1].values())
    assert len(job.result["items"]) == 2
    assert any("放大修复" in c for c in job.changes)


async def test_image_missing_model_message(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    comfy.choices_map["UNETLoader"] = ["something_else.safetensors"]
    job = jm.submit_image({"template_id": "realistic", "prompt": "x"})
    await wait_job(jm, job)
    assert job.status == "failed"
    assert "缺少" in job.error and "模型中心" in job.error


async def test_image_failure_translated(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    comfy.fail_msg = "CUDA out of memory.（非 OOM 异常类型但文本像 OOM）" if False else "Address already in use"
    job = jm.submit_image({"template_id": "anime", "prompt": "x"})
    await wait_job(jm, job)
    assert job.status == "failed"
    assert job.error_zh and "端口" in job.error_zh["title"]


async def test_video_t2v_and_oom_retry(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    job = jm.submit_video({"prompt": "电影感镜头，雨夜街道", "mode": "t2v"})
    await wait_job(jm, job)
    assert job.status == "done", job.error
    assert job.result["items"][0]["path"].endswith(".mp4")
    s = wangp.settings_seen[0]
    assert s["model_type"] == "minimax_h3_fl2va_pruned"
    assert s["resolution"] == "832x480" and s["video_length"] == 124
    assert wangp.low_vram_levels[0] == 0
    meta = json.loads(open(job.result["items"][0]["path"] + ".json", encoding="utf-8").read())
    assert meta["kind"] == "video" and meta["unverified"] is True

    # OOM 重试（2 次：① 低显存参数 ② 降分辨率）
    wangp.oom_times = 2
    job2 = jm.submit_video({"prompt": "neon train", "mode": "t2v", "resolution": "832x480", "frames": 124, "steps": 8})
    await wait_job(jm, job2)
    assert job2.status == "done", job2.error
    assert any("第 1 次重试" in c for c in job2.changes)
    assert any("第 2 次重试" in c for c in job2.changes)
    assert any("4.5" in c for c in job2.changes)
    assert any("624×360" in c for c in job2.changes)
    assert wangp.low_vram_levels[-1] == 1
    assert wangp.settings_seen[-1]["resolution"] == "624x360"


async def test_video_i2v_upload_and_unavailable(cfg):
    jm, comfy, wangp = build_jobs(cfg)
    wangp.available_flag = False
    job = jm.submit_video({"prompt": "x", "mode": "t2v"})
    await wait_job(jm, job)
    assert job.status == "failed" and "WanGP 未就绪" in job.error
    wangp.available_flag = True
    b64 = "data:image/png;base64," + base64.b64encode(PNG).decode()
    job2 = jm.submit_video({"prompt": "a running cat", "mode": "i2v", "image_b64": b64})
    await wait_job(jm, job2)
    assert job2.status == "done", job2.error
    s = wangp.settings_seen[-1]
    assert s["image_prompt_type"] == "S" and s["image_start"].endswith(".png")


# ---------------- FastAPI 接口 ----------------
@pytest.fixture
def api(cfg):
    ctx = AppContext(cfg)
    comfy, wangp = FakeComfy(), FakeWangP()
    ctx.comfy = comfy
    ctx.wangp = wangp
    ctx.gpu_monitor = no_gpu()
    ctx.jobs.comfy = comfy
    ctx.jobs.wangp = wangp
    ctx.jobs.gpu_monitor = ctx.gpu_monitor
    ctx.jobs.gpu_mutex = GpuMutex()
    ctx.gpu_mutex = ctx.jobs.gpu_mutex
    app = create_app(ctx=ctx)
    with TestClient(app) as client:
        yield client, ctx, comfy, wangp


def wait_api_job(client, job_id, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get(f"/api/jobs/{job_id}").json()
        if r["status"] not in ("queued", "running", "retrying"):
            return r
        time.sleep(0.05)
    return r


def test_api_health_about_config(api, cfg):
    client, ctx, *_ = api
    h = client.get("/api/health").json()
    assert h["ok"] and h["unverified"]
    a = client.get("/api/about").json()
    assert "WanGP" in a["wangp_disclosure"] and "不打包" in a["not_bundled"]
    cfg.set("network.civitai_api_key", "civ-XYZ-123456789")
    # 打码返回；掩码回传不覆盖真值
    pub = client.get("/api/config").json()
    assert "civ-XYZ-123456789" not in json.dumps(pub)
    r = client.post("/api/config", json={"patch": {"network": {"civitai_api_key": "civ***89", "civitai_proxy": "http://127.0.0.1:7890"}}})
    assert r.status_code == 200
    assert ctx.config.get("network.civitai_api_key") == "civ-XYZ-123456789"
    assert ctx.config.get("network.civitai_proxy") == "http://127.0.0.1:7890"


def test_api_templates_translate_status_logs(api):
    client, ctx, *_ = api
    t = client.get("/api/templates").json()
    assert len(t["templates"]) == 5
    assert t["templates"][0]["stats"]["available"] is False
    tr = client.post("/api/prompts/translate", json={"text": "一只猫"}).json()
    assert "cat" in tr["text"]
    st = client.get("/api/status").json()
    assert "services" in st and "gpu" in st and st["gpu"]["available"] is False
    ctx.processes.append_log("comfyui", "stdout", "CUDA out of memory")
    logs = client.get("/api/logs/comfyui").json()["entries"]
    assert logs and logs[-1]["translation"]["is_oom"] is True
    assert client.get("/api/logs/unknown").status_code == 404


def test_api_image_and_video_generate(api):
    client, ctx, comfy, wangp = api
    r = client.post("/api/image/generate", json={"template_id": "realistic", "prompt": "a cat", "seed": 1})
    assert r.status_code == 200
    job = wait_api_job(client, r.json()["id"])
    assert job["status"] == "done", job
    assert job["result"]["items"]
    r2 = client.post("/api/video/generate", json={"prompt": "ocean waves", "mode": "t2v"})
    job2 = wait_api_job(client, r2.json()["id"])
    assert job2["status"] == "done", job2
    assert client.post("/api/image/generate", json={"prompt": ""}).status_code == 400
    # 画廊
    g = client.get("/api/gallery").json()
    assert len(g["items"]) >= 2
    p = g["items"][0]["path"]
    f = client.get("/api/gallery/file", params={"path": p})
    assert f.status_code == 200
    assert client.get("/api/gallery/file", params={"path": "/etc/passwd"}).status_code == 403
    # 取消不存在的任务
    assert client.post("/api/jobs/nope/cancel").json()["ok"] is False
    assert client.get("/api/jobs/nope").status_code == 404


def test_api_metadata_and_library_and_ab(api):
    client, ctx, *_ = api
    # 带 ComfyUI 元数据的 PNG
    api_prompt = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}}, "6": {"class_type": "KSampler", "inputs": {"steps": 20, "cfg": 7, "sampler_name": "euler", "scheduler": "normal", "seed": 1, "positive": ["3", 0], "negative": ["4", 0]}}, "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat"}}, "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad"}}}
    img = Image.new("RGB", (8, 8))
    info = PngInfo()
    info.add_text("prompt", json.dumps(api_prompt))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    meta = client.post("/api/metadata/inspect", json={"image_b64": b64}).json()
    assert meta["format"] == "comfyui" and meta["steps"] == 20 and meta["required_models"]
    # 反推：未配置 → 明确说明近似反推
    rev = client.post("/api/reverse", json={"image_b64": b64}).json()
    assert rev["ok"] is False and rev["note"] == "近似反推，非原始提示词"
    # 提示词库
    p = client.post("/api/library/prompts", json={"text": "a beautiful cat", "title": "猫", "favorite": True}).json()
    assert len(client.get("/api/library/prompts?favorite=true").json()["items"]) == 1
    assert client.post(f"/api/library/prompts/{p['id']}/favorite").json()["favorite"] is False
    c = client.post("/api/library/characters", json={"name": "小明", "prompt_en": "1boy"}).json()
    assert client.get("/api/library/characters").json()["items"][0]["name"] == "小明"
    # A/B 偏好
    r = client.post("/api/ab/choose", json={"style_id": "anime", "candidates": [{"params": {"steps": 28}}, {"params": {"steps": 34}}], "winner_index": 1}).json()
    assert r["remembered"]["steps"] == 34
    assert "anime" in client.get("/api/preferences").json()["styles"]


def test_api_models_catalog_pickle_409(api):
    client, ctx, *_ = api
    cat = client.get("/api/catalog").json()
    assert len(cat["items"]) >= 8
    r = client.post("/api/models/download", json={"url": "https://hf-mirror.com/x/bad.ckpt", "filename": "bad.ckpt", "model_type": "checkpoint"})
    assert r.status_code == 409
    assert r.json()["requires_confirmation"] is True
    assert "二次确认" in r.json()["detail"]


def test_api_doctor_and_queue_and_lan(api):
    client, ctx, *_ = api
    d = client.get("/api/doctor").json()
    assert len(d["checks"]) >= 10 and "fixes" in d
    diag = client.get("/api/doctor/diagnostics")
    assert diag.status_code == 200
    assert diag.json()["secrets_included"] is False
    # 夜间队列
    it = client.post("/api/queue/add", json={"kind": "image", "template_id": "realistic", "prompt": "q cat"}).json()
    assert it["status"] == "pending"
    assert any(x["id"] == it["id"] for x in client.get("/api/queue").json()["items"])
    # 手机遥控
    st = client.get("/api/lan/status").json()
    assert st["enabled"] is False
    en = client.post("/api/lan/enable", json={"password": "Weak"}).json() if False else None
    r = client.post("/api/lan/enable", json={"password": ""})
    assert r.status_code == 200 and r.json()["password"]
    pwd = r.json()["password"]
    assert client.get("/api/lan/status").json()["enabled"] is True
    # 局域网外部主机：未带令牌 → 401
    from fastapi.testclient import TestClient as TC

    with TC(client.app, client=("192.168.1.20", 5555)) as ext:
        assert ext.get("/api/health").status_code == 401
        login = ext.post("/api/remote/login", json={"password": "wrong-password-xx"})
        assert login.status_code == 401
        login = ext.post("/api/remote/login", json={"password": pwd})
        assert login.status_code == 200
        tok = login.json()["token"]
        assert ext.get("/api/health", headers={"X-Remote-Token": tok}).status_code == 200
    assert client.post("/api/lan/disable").json()["enabled"] is False
