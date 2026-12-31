"""v3.0.0 新接口测试（FastAPI TestClient，全部走真实路由）。"""
from __future__ import annotations

import base64
import io
import shutil
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Config
from app.gpu_mutex import GpuMutex
from app.server import AppContext, create_app

ROOT = Path(__file__).resolve().parent.parent
HELPER = ROOT / "tests" / "helpers" / "fake_tts_cli.py"
FF = shutil.which("ffmpeg") or ""
FP = shutil.which("ffprobe") or ""
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


def real_png(size=(48, 32), color=(90, 160, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class FakeClient:
    def __init__(self, facade):
        self.facade = facade
        self.submitted = []

    async def submit(self, wf):
        self.submitted.append(wf)
        return f"p{len(self.submitted)}"

    async def wait(self, pid, **kw):
        return {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        self.facade.uploads.append(filename)
        return f"{subfolder}/{filename}" if subfolder else filename

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class FakeComfy:
    def __init__(self, nodes=()):
        self.client = FakeClient(self)
        self.nodes = set(nodes)
        self.uploads = []
        self.freed = 0
        self.choices_map = {
            "CheckpointLoaderSimple": ["sd_xl_base_1.0.safetensors"],
            "UNETLoader": ["flux-2-klein-4b-fp8.safetensors", "z_image_turbo_nvfp4.safetensors"],
            "UnetLoaderGGUF": ["flux-2-klein-4b-Q4_K_M.gguf"],
            "CLIPLoader": ["qwen_3_4b.safetensors", "qwen_3_4b_fp8_mixed.safetensors"],
            "VAELoader": ["flux2-vae.safetensors", "ae.safetensors"],
            "UpscaleModelLoader": ["RealESRGAN_x4plus.pth"],
        }

    async def is_alive(self):
        return True

    async def ensure_ready(self):
        return None

    async def free(self):
        self.freed += 1

    async def stop_if_owned(self):
        return False

    async def restart_with_reserve(self, g):
        return False

    async def choices(self, node_cls, field):
        return self.choices_map.get(node_cls, [])

    async def has_node(self, node_cls):
        return node_cls in self.nodes

    async def capabilities(self):
        return {"gguf": "UnetLoaderGGUF" in self.nodes, "sam3": "SAM3_Detect" in self.nodes, "frame_interpolation": False, "seedvr2": False, "zimage": "ModelSamplingAuraFlow" in self.nodes, "online": True, "note": "测试替身"}


class FakeWangP:
    def available(self):
        return False

    def client(self):  # pragma: no cover
        raise RuntimeError("不需要")


def no_gpu():
    return GpuMonitorStub()


class GpuMonitorStub:
    def query(self):
        return {"available": False, "gpus": [], "free_mb": None, "used_mb": None}

    def free_mb(self):
        return None


def build_client(cfg, nodes=("UnetLoaderGGUF", "ModelSamplingAuraFlow", "EmptySD3LatentImage")):
    ctx = AppContext(cfg)
    comfy = FakeComfy(nodes)
    ctx.comfy = comfy
    ctx.wangp = FakeWangP()
    ctx.gpu_monitor = no_gpu()
    ctx.jobs.comfy = comfy
    ctx.jobs.wangp = ctx.wangp
    ctx.jobs.gpu_monitor = ctx.gpu_monitor
    ctx.jobs.gpu_mutex = GpuMutex()
    ctx.gpu_mutex = ctx.jobs.gpu_mutex
    ctx.post_queue.processor = ctx.post_processor = __import__("app.video_post", fromlist=["VideoPostProcessor"]).VideoPostProcessor(cfg, comfy_caps_fn=ctx.comfy_caps)
    ctx.post_queue.processor = ctx.post_processor
    ctx.matting = __import__("app.mask_tools", fromlist=["MattingService"]).MattingService(cfg, comfy_caps_fn=ctx.comfy_caps)
    return create_app(ctx=ctx), ctx


@pytest.fixture
def api(cfg):
    app, ctx = build_client(cfg)
    with TestClient(app) as client:
        yield client, ctx


# ---------------------------------------------------------------- 能力 / 工作流
def test_capabilities_and_workflow_preview(api):
    client, ctx = api
    r = client.get("/api/v2/comfy/capabilities").json()
    assert r["caps"]["gguf"] is True and r["caps"]["zimage"] is True
    assert "UnetLoaderGGUF" in r["meaning"]["gguf"]

    g = client.post("/api/v2/workflows/preview", json={"engine": "flux2_gguf", "params": {"prompt": "cat", "width": 512, "height": 512, "seed": 1}})
    assert g.status_code == 200
    assert "UnetLoaderGGUF" in g.json()["nodes"]
    z = client.post("/api/v2/workflows/preview", json={"engine": "zimage_turbo", "params": {"prompt": "cat"}})
    assert "ModelSamplingAuraFlow" in z.json()["nodes"]
    s = client.post("/api/v2/workflows/preview", json={"engine": "sdxl", "params": {"prompt": "cat"}})
    assert s.status_code == 200 and "CheckpointLoaderSimple" in s.json()["nodes"]
    assert client.post("/api/v2/workflows/preview", json={"engine": "nope"}).status_code == 400


# ---------------------------------------------------------------- 配音 / 配乐 / 合成
def test_audio_backends_and_voiceover(api, cfg):
    client, ctx = api
    r = client.get("/api/v2/audio/backends").json()
    assert [i["id"] for i in r["tts"]["items"]] == ["qwen3_tts", "kokoro_onnx", "custom_command"]
    assert r["tts"]["available"] == []
    assert "Vivian" in [v["id"] for v in r["voices"]["qwen3_tts"]]

    # 创建工程（分镜 + 台词）
    proj = client.post("/api/v2/storyboard/projects", json={"title": "配音工程", "script": "第一镜\n第二镜", "max_shots": 2}).json()
    for i, sc in enumerate(proj["scenes"]):
        client.put(f"/api/v2/storyboard/projects/{proj['id']}/scenes/{sc['id']}", json={"subtitle": f"第{i + 1}句台词", "duration_s": 3.0})

    # 没有后端 → 诚实降级 + 明确怎么装
    res = client.post("/api/v2/audio/voiceover", json={"project_id": proj["id"]}).json()
    assert res["ok"] is False and res["degraded"] is True
    assert res["hints"] and res["how_to"]

    # 配好外部命令后端 → 真跑
    cfg.set("audio.custom_tts_cmd", f'"{sys.executable}" "{HELPER}" {{text_file}} {{out}}')
    res2 = client.post("/api/v2/audio/voiceover", json={"project_id": proj["id"]}).json()
    assert res2["ok"] is True, res2
    assert Path(res2["voice_path"]).exists()
    saved = client.get(f"/api/v2/storyboard/projects/{proj['id']}").json()
    assert saved["audio"]["ok"] is True
    assert saved["output"]["voice_path"] == res2["voice_path"]

    # 媒体文件读取：配音整轨在工作台的「数据」目录里，允许读
    f = client.get("/api/v2/media/file", params={"path": res2["voice_path"]})
    assert f.status_code == 200
    assert client.get("/api/v2/media/file", params={"path": "/etc/resolv.conf"}).status_code == 403

    # 配乐：没有来源 → 诚实拒绝
    bgm = client.post("/api/v2/audio/bgm", json={"prompt": "calm"}).json()
    assert bgm["ok"] is False and bgm["degraded"] is True


@pytest.mark.skipif(not (FF and FP), reason="需要 ffmpeg")
def test_audio_mix_endpoint(api, cfg):
    client, ctx = api
    src = cfg.output_dir / "src" / "clip.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    import subprocess

    subprocess.run(
        [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=3", "-f", "lavfi", "-i", "sine=frequency=300:duration=3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)],
        check=True,
    )
    voice = cfg.data_dir / "v.wav"
    voice.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=500:duration=2", "-c:a", "pcm_s16le", str(voice)], check=True)
    r = client.post("/api/v2/audio/mix", json={"video_path": str(src), "voice_path": str(voice), "loudnorm": True}).json()
    assert r["ok"] is True, r
    assert r["has_audio"] is True
    # 输出必须落在成品目录；越界路径被拒
    assert str(cfg.output_dir) in r["output_path"]
    bad = client.post("/api/v2/audio/mix", json={"video_path": str(src), "output": "/etc/evil.mp4"})
    assert bad.status_code == 403


# ---------------------------------------------------------------- 参数矩阵
def test_grid_plan_create_run_html(api, cfg):
    client, ctx = api
    assert client.post("/api/v2/grid/plan", json={"axes": {}}).status_code == 400
    big = client.post("/api/v2/grid/plan", json={"axes": {"model": [f"m{i}" for i in range(8)], "steps": [1, 2, 3, 4, 5, 6, 7, 8]}})
    assert big.status_code == 400 and "超过安全上限" in big.json()["detail"]

    plan = client.post("/api/v2/grid/plan", json={"axes": {"model": ["realistic", "anime"], "steps": [8, 16]}}).json()
    assert plan["count"] == 4

    run = client.post("/api/v2/grid/runs", json={"axes": {"model": ["realistic", "anime"], "steps": [8, 16]}, "prompt": "a cat", "title": "API 矩阵"}).json()
    assert run["count"] == 4
    res = client.post(f"/api/v2/grid/runs/{run['id']}/run", json={"wait": True}).json()
    assert res["ok"] is True and res["done"] == 4
    got = client.get(f"/api/v2/grid/runs/{run['id']}").json()
    assert all(c["status"] == "done" for c in got["cells"])
    html = client.post(f"/api/v2/grid/runs/{run['id']}/html").json()
    assert html["ok"] is True and html["embedded"] == 4
    page = client.get(f"/api/v2/grid/runs/{run['id']}/html")
    assert page.status_code == 200 and "data:image/png;base64," in page.text
    assert "http://" not in page.text and "https://" not in page.text
    items = client.get("/api/v2/grid/runs").json()["items"]
    assert any(i["id"] == run["id"] for i in items)
    assert client.get("/api/v2/grid/runs/nope").status_code == 404


# ---------------------------------------------------------------- 视频后处理
@pytest.mark.skipif(not (FF and FP), reason="需要 ffmpeg")
def test_post_catalog_apply_and_queue(api, cfg):
    client, ctx = api
    cat = client.get("/api/v2/post/catalog").json()
    assert len(cat["items"]) >= 9
    src = cfg.output_dir / "p" / "src.mp4"
    src.parent.mkdir(parents=True, exist_ok=True)
    import subprocess

    subprocess.run(
        [FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    r = client.post("/api/v2/post/apply", json={"source": str(src), "ops": [{"op": "trim", "start": 0, "duration": 1}]}).json()
    assert r["ok"] is True, r
    assert Path(r["output_path"]).exists()

    item = client.post("/api/v2/post/queue", json={"source": str(src), "ops": [{"op": "scale", "resolution": "480x480", "mode": "pad"}]}).json()
    assert item["status"] == "pending"
    started = client.post("/api/v2/post/queue/start", json={"wait": True}).json()
    assert started["done"] == 1
    q = client.get("/api/v2/post/queue").json()
    assert q["items"][0]["status"] == "done"
    assert client.post("/api/v2/post/queue/clear").json()["removed"] == 1
    assert client.post("/api/v2/post/queue", json={"source": "/nope.mp4", "ops": [{"op": "trim", "duration": 1}]}).status_code == 400


# ---------------------------------------------------------------- 抠图
def test_mask_endpoints(api, cfg):
    client, ctx = api
    b = client.get("/api/v2/mask/backends").json()
    assert b["canvas"]["available"] is True
    assert b["sam3_comfy"]["available"] is False  # fake 里没有 SAM3_Detect
    b64 = "data:image/png;base64," + base64.b64encode(real_png()).decode()
    r = client.post("/api/v2/mask/apply", json={"image_b64": b64, "feather": 1.5, "ops": [{"op": "dilate", "radius": 2}]}).json()
    assert r["ok"] is True and r["bytes"] > 0
    assert base64.b64decode(r["png_b64"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.post("/api/v2/mask/apply", json={}).status_code == 400
    rem = client.post("/api/v2/mask/rembg", json={"image_b64": b64})
    assert rem.status_code == 409 and rem.json()["detail"]
    sam = client.get("/api/v2/mask/sam3").json()
    assert sam["available"] is False and sam["how_to"]


# ---------------------------------------------------------------- 向导 / 模式 / 统计
def test_setup_check_audio_detects_external_kokoro_venv(api, cfg, tmp_path, monkeypatch):
    client, ctx = api
    for key in ("LOWVRAM_KOKORO_PYTHON", "KOKORO_PYTHON", "LOWVRAM_KOKORO_VENV", "KOKORO_VENV", "LOWVRAM_KOKORO_MODEL_DIR", "KOKORO_MODEL_DIR"):
        monkeypatch.delenv(key, raising=False)
    venv = tmp_path / "kokoro-venv"
    (venv / "Scripts").mkdir(parents=True)
    (venv / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    pkg = venv / "Lib" / "site-packages" / "kokoro"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    model = tmp_path / "kokoro-model"
    model.mkdir()
    cfg.set("audio.kokoro.venv", str(venv))
    cfg.set("audio.kokoro.model_dir", str(model))

    chk = client.get("/api/v2/setup/check").json()
    step = next(s for s in chk["steps"] if s["id"] == "audio")
    assert step["status"] == "ok"
    assert "配音后端 Kokoro 已检测到" in step["detail"]
    assert "独立环境：" + str(venv) in step["detail"]
    assert "配乐后端未检测到" in step["detail"]

    backends = client.get("/api/v2/audio/backends").json()
    k = next(i for i in backends["tts"]["items"] if i["id"] == "kokoro_onnx")
    assert k["available"] is True and k["source"] == "external_venv"
    assert k["venv_path"] == str(venv) and k["kokoro_model_dir"] == str(model)


def test_setup_check_and_apply(api, cfg):
    client, ctx = api
    chk = client.get("/api/v2/setup/check").json()
    assert chk["steps"] and chk["counts"]["fail"] >= 1  # ComfyUI/WanGP 未填
    assert chk["ready"] is False
    res = client.post("/api/v2/setup/apply", json={"output_dir": str(cfg.output_dir), "ffmpeg": FF or "", "mode": "advanced"}).json()
    assert res["ok"] is True
    assert ctx.config.get("paths.output_dir") == str(cfg.output_dir)
    assert ctx.config.get("ui.mode") == "advanced"
    assert ctx.config.get("ui.wizard_done") is True
    cfg_path = Path(ctx.config.path)
    assert cfg_path.exists()
    # 第二次应用必须留下备份
    res2 = client.post("/api/v2/setup/apply", json={"ffprobe": FP or "", "mark_done": False}).json()
    assert res2["backup_path"] and Path(res2["backup_path"]).exists()


def test_ui_mode_and_stats(api, cfg):
    client, ctx = api
    assert client.get("/api/v2/ui/mode").json()["mode"] == "novice"
    assert client.post("/api/v2/ui/mode", json={"mode": "advanced"}).json()["mode"] == "advanced"
    assert client.post("/api/v2/ui/mode", json={"mode": "hacker"}).status_code == 400
    st = client.get("/api/v2/stats/local").json()
    assert st["available"] is False and "暂无实测记录" in st["note"]
    ctx.prefs.record_run("image", "realistic", 12.0, vram_used_mb=6000, success=True)
    ctx.prefs.record_run("image", "realistic", 20.0, vram_used_mb=7000, success=False, oom=True)
    st2 = client.get("/api/v2/stats/local").json()
    assert st2["available"] is True
    it = st2["items"][0]
    assert it["runs"] == 2 and it["success"] == 1 and it["failed"] == 1 and it["oom"] == 1
    assert it["max_vram_mb"] == 7000.0
