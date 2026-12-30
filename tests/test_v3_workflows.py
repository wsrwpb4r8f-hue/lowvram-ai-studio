"""v3.0.0 工作流构造 + GGUF / Z-Image 节点预检测试。"""
from __future__ import annotations

import asyncio
import time

import pytest

from app.comfy_client import ComfyClient
from app.config import Config
from app.gallery import GalleryStore
from app.gpu_mutex import GpuMutex
from app.jobs import ComfyFacade, JobManager
from app.preferences import PreferenceStore
from app.vram import GpuMonitor
from app.workflows import (
    WorkflowError,
    build_flux2_gguf_txt2img,
    build_zimage_turbo_txt2img,
    required_node_classes,
    validate_workflow,
    workflow_model_refs,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


# ---------------------------------------------------------------- 工作流结构
def test_flux2_gguf_uses_official_node_names():
    wf = build_flux2_gguf_txt2img(
        unet_gguf="flux-2-klein-4b-Q4_K_M.gguf",
        clip="qwen_3_4b.safetensors",
        vae="flux2-vae.safetensors",
        prompt="a cat",
        width=832,
        height=1216,
        seed=42,
    )
    classes = [n["class_type"] for n in wf.values()]
    assert "UnetLoaderGGUF" in classes
    assert wf["1"]["inputs"] == {"unet_name": "flux-2-klein-4b-Q4_K_M.gguf"}  # 官方只有一个必填输入
    clip = next(n for n in wf.values() if n["class_type"] == "CLIPLoader")
    assert clip["inputs"]["type"] == "flux2"
    ks = next(n for n in wf.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["steps"] == 4 and ks["inputs"]["cfg"] == 1.0
    assert ks["inputs"]["sampler_name"] == "euler" and ks["inputs"]["scheduler"] == "simple"
    assert any(n["class_type"] == "ConditioningZeroOut" for n in wf.values())
    assert any(n["class_type"] == "EmptyFlux2LatentImage" for n in wf.values())
    validate_workflow(wf)


def test_flux2_gguf_clip_loader_switch_and_loras():
    wf = build_flux2_gguf_txt2img(
        unet_gguf="x.gguf",
        clip="qwen3-4b-Q4_K_M.gguf",
        vae="flux2-vae.safetensors",
        prompt="p",
        width=512,
        height=512,
        seed=1,
        clip_gguf=True,
        loras=[{"name": "sytle.safetensors", "strength": 0.7}],
    )
    assert any(n["class_type"] == "CLIPLoaderGGUF" for n in wf.values())
    assert not any(n["class_type"] == "CLIPLoader" for n in wf.values())
    lora = next(n for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly")
    assert lora["inputs"]["strength_model"] == 0.7
    refs = workflow_model_refs(wf)
    assert "x.gguf" in refs["unet"] and "qwen3-4b-Q4_K_M.gguf" in refs["clip"]


def test_zimage_turbo_matches_official_template():
    wf = build_zimage_turbo_txt2img(
        unet="z_image_turbo_nvfp4.safetensors",
        clip="qwen_3_4b_fp8_mixed.safetensors",
        vae="ae.safetensors",
        prompt="一只猫在窗台上",
        width=1024,
        height=1024,
        seed=7,
    )
    by_cls = {n["class_type"]: n for n in wf.values()}
    assert by_cls["UNETLoader"]["inputs"]["unet_name"] == "z_image_turbo_nvfp4.safetensors"
    assert by_cls["CLIPLoader"]["inputs"]["type"] == "lumina2"  # 必须是 lumina2
    assert by_cls["ModelSamplingAuraFlow"]["inputs"]["shift"] == 3.0
    assert by_cls["EmptySD3LatentImage"]["inputs"]["width"] == 1024
    ks = by_cls["KSampler"]["inputs"]
    assert ks["steps"] == 8 and ks["cfg"] == 1.0
    assert ks["sampler_name"] == "res_multistep" and ks["scheduler"] == "simple"
    # 负向必须是 ConditioningZeroOut（空 CLIPTextEncode 是错的）
    assert by_cls["ConditioningZeroOut"]["inputs"]["conditioning"] == [by_cls["CLIPTextEncode"]["class_type"] and "5", 0]
    validate_workflow(wf)


def test_validate_workflow_rejects_broken():
    with pytest.raises(WorkflowError):
        validate_workflow({})
    bad = build_zimage_turbo_txt2img(unet="u", clip="c", vae="v", prompt="p")
    bad["8"]["inputs"]["model"] = ["999", 0]
    with pytest.raises(WorkflowError):
        validate_workflow(bad)
    no_save = {k: v for k, v in bad.items() if v["class_type"] != "SaveImage"}
    with pytest.raises(WorkflowError):
        validate_workflow(no_save)


def test_required_node_classes():
    gguf = build_flux2_gguf_txt2img(unet_gguf="u.gguf", clip="c", vae="v", prompt="p", width=512, height=512, seed=1)
    assert required_node_classes(gguf) == ["UnetLoaderGGUF"]


# ---------------------------------------------------------------- 作业层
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
        return filename

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG


class FakeComfy:
    def __init__(self, *, nodes=(), choices=None):
        self.client = FakeClient(self)
        self.nodes = set(nodes)
        self.choices_map = choices or {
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
        return None

    async def stop_if_owned(self):
        return False

    async def restart_with_reserve(self, g):
        return False

    async def choices(self, node_cls, field):
        return self.choices_map.get(node_cls, [])

    async def has_node(self, node_cls):
        return node_cls in self.nodes


class FakeWangP:
    def available(self):
        return False

    def client(self):  # pragma: no cover
        raise RuntimeError("不需要")


def no_gpu() -> GpuMonitor:
    return GpuMonitor(runner=lambda cmd, **kw: (_ for _ in ()).throw(FileNotFoundError()))


def build_jobs(cfg, comfy):
    return JobManager(cfg, comfy, FakeWangP(), GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), no_gpu())


async def wait_job(job, timeout=5.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.02)
    return job


async def test_gguf_missing_node_gives_chinese_install_guide(cfg):
    comfy = FakeComfy(nodes=())
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "engine_override": "flux2_gguf", "seed": 1})
    await wait_job(job)
    assert job.status == "failed"
    assert "ComfyUI-GGUF" in job.error and "custom_nodes" in job.error
    assert "models/unet" in job.error
    assert comfy.client.submitted == []  # 绝不盲提交


async def test_gguf_runs_when_node_present(cfg):
    comfy = FakeComfy(nodes={"UnetLoaderGGUF"})
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "engine_override": "flux2_gguf", "seed": 1, "steps": 12})
    await wait_job(job)
    assert job.status == "done", job.error
    wf = comfy.client.submitted[0]
    assert any(n["class_type"] == "UnetLoaderGGUF" for n in wf.values())
    ks = next(n for n in wf.values() if n["class_type"] == "KSampler")
    assert ks["inputs"]["steps"] == 8 and ks["inputs"]["cfg"] == 1.0  # 蒸馏档夹到 ≤8 步、CFG 1
    assert any("进阶引擎" in c for c in job.changes)


async def test_zimage_requires_new_core_nodes(cfg):
    comfy = FakeComfy(nodes=set())
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image({"template_id": "cinematic", "prompt": "x", "engine_override": "zimage_turbo"})
    await wait_job(job)
    assert job.status == "failed"
    assert "Z-Image" in job.error and "v0.36" in job.error


async def test_zimage_builds_correctly_when_supported(cfg):
    comfy = FakeComfy(nodes={"ModelSamplingAuraFlow", "EmptySD3LatentImage"})
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image({"template_id": "cinematic", "prompt": "x", "engine_override": "zimage_turbo", "seed": 3, "steps": 20, "cfg": 7})
    await wait_job(job)
    assert job.status == "done", job.error
    wf = comfy.client.submitted[0]
    by_cls = {n["class_type"]: n for n in wf.values()}
    assert by_cls["KSampler"]["inputs"]["steps"] == 8
    assert by_cls["KSampler"]["inputs"]["cfg"] == 1.0
    assert by_cls["CLIPLoader"]["inputs"]["type"] == "lumina2"


async def test_gguf_rejects_non_txt2img(cfg):
    comfy = FakeComfy(nodes={"UnetLoaderGGUF"})
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image(
        {
            "template_id": "realistic",
            "prompt": "x",
            "engine_override": "flux2_gguf",
            "mode": "img2img",
            "image_b64": "data:image/png;base64," + __import__("base64").b64encode(PNG).decode(),
        }
    )
    await wait_job(job)
    assert job.status == "failed"
    assert "只支持文生图" in job.error


async def test_unknown_engine_override(cfg):
    comfy = FakeComfy()
    jm = build_jobs(cfg, comfy)
    job = jm.submit_image({"template_id": "realistic", "prompt": "x", "engine_override": "magic"})
    await wait_job(job)
    assert job.status == "failed" and "未知的引擎" in job.error


# ---------------------------------------------------------------- 能力探测
class ObjInfoClient:
    def __init__(self, known):
        self.known = known

    async def get(self, url):
        node = url.rsplit("/", 1)[-1]

        class R:
            status_code = 200 if node in self.known else 404

            @staticmethod
            def json():
                return {node: {"input": {}}} if node in self.known else {}

        return R()


async def test_comfy_facade_capabilities(cfg):
    fc = ComfyFacade.__new__(ComfyFacade)  # 只测能力方法
    fc.config = cfg
    fc.client = type("C", (), {"client": ObjInfoClient({"UnetLoaderGGUF", "SAM3_Detect"}), "_url": staticmethod(lambda p: p)})()
    fc.processes = None
    fc.gpu_monitor = None

    async def alive():
        return True

    fc.is_alive = alive
    caps = await fc.capabilities()
    assert caps["gguf"] is True and caps["sam3"] is True
    assert caps["frame_interpolation"] is False and caps["seedvr2"] is False
    assert caps["online"] is True


async def test_comfy_facade_capabilities_offline(cfg):
    fc = ComfyFacade.__new__(ComfyFacade)
    fc.config = cfg
    fc.client = ComfyClient("http://127.0.0.1:1")  # 不会真的连上
    fc.processes = None
    fc.gpu_monitor = None

    async def alive():
        return False

    fc.is_alive = alive
    caps = await fc.capabilities()
    assert caps["online"] is False and caps["gguf"] is False
    assert "未运行" in caps["note"]


# ---------------------------------------------------------------- 本机性能历史
async def test_failed_image_job_recorded_in_local_stats(cfg):
    comfy = FakeComfy(nodes=set())
    jm = build_jobs(cfg, comfy)
    ok_job = jm.submit_image({"template_id": "realistic", "prompt": "ok cat", "seed": 1})
    await wait_job(ok_job)
    assert ok_job.status == "done", ok_job.error
    bad_job = jm.submit_image({"template_id": "realistic", "prompt": "x", "engine_override": "flux2_gguf"})
    await wait_job(bad_job)
    assert bad_job.status == "failed"
    ov = jm.prefs.stats_overview()
    assert ov["available"] is True
    item = ov["items"][0]
    assert item["runs"] == 2 and item["success"] == 1 and item["failed"] == 1
    assert item["kind"] == "image"
