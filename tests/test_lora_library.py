import asyncio
import json
import os
import struct
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import lora_library as ll
from app.config import Config
from app.gpu_mutex import GpuMutex
from app.jobs import JobManager
from app.preferences import PreferenceStore
from app.gallery import GalleryStore
from app.server import AppContext, create_app
from app.workflows import build_flux2_txt2img, build_sdxl_txt2img, validate_workflow, workflow_model_refs

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 64


def make_safetensors(path: Path, metadata: dict | None = None, tensor_names=("lora_unet_down_blocks_0.lora_down.weight",)):
    header = {"__metadata__": metadata or {}}
    offset = 0
    for name in tensor_names:
        header[name] = {"dtype": "F16", "shape": [4], "data_offsets": [offset, offset + 8]}
        offset += 8
    hb = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * offset)
    return path


def setup_loras(cfg, tmp_path):
    ldir = tmp_path / "models" / "loras"
    cfg.set("paths.loras_dir", str(ldir))
    cfg.save()
    return ldir


def test_read_header_and_corrupt_file(tmp_path):
    p = make_safetensors(tmp_path / "a.safetensors", {"ss_tag_frequency": json.dumps({"f": {"foo": 3}})})
    hdr = ll.read_safetensors_header(p)
    assert hdr["ok"] is True and len(hdr["tensor_keys"]) == 1
    assert json.loads(hdr["metadata"]["ss_tag_frequency"]) == {"f": {"foo": 3}}
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"not safetensors at all")
    h = ll.read_safetensors_header(bad)
    assert h["ok"] is False and "头部" in h["error"]
    assert ll.read_safetensors_header(tmp_path / "missing.safetensors")["ok"] is False


def test_trigger_extraction_priority(tmp_path):
    meta = {
        "ss_tag_frequency": json.dumps({"dir": {"1girl": 100, "solo": 90, "mylora_style": 80, "long hair": 40, "smile": 10}}),
        "ss_activation_tags": "act_one, act_two",
        "modelspec.tags": "tagA, tagB",
    }
    # 1) civitai.info 优先
    side = {"civitai_info": {"trainedWords": ["civ_word"]}, "a1111_json": None}
    assert ll.extract_triggers(meta, side) == (["civ_word"], "civitai.info: trainedWords")
    # 2) A1111 .json
    side = {"civitai_info": None, "a1111_json": {"activation text": "alpha, beta"}}
    assert ll.extract_triggers(meta, side)[0] == ["alpha", "beta"]
    # 3) ss_activation_tags
    side = {"civitai_info": None, "a1111_json": None}
    assert ll.extract_triggers(meta, side) == (["act_one", "act_two"], "safetensors: ss_activation_tags")
    # 4) ss_tag_frequency：排除通用词、按频次
    meta2 = {"ss_tag_frequency": meta["ss_tag_frequency"]}
    trig, src = ll.extract_triggers(meta2, side)
    assert trig[:2] == ["mylora style", "long hair"] and "1girl" not in trig and "ss_tag_frequency" in src
    # 5) modelspec.tags
    assert ll.extract_triggers({"modelspec.tags": "x, y"}, side)[0] == ["x", "y"]
    assert ll.extract_triggers({}, side) == ([], "")


def test_infer_architecture():
    assert ll.infer_architecture({"ss_base_model_version": "sdxl_base_v1-0"}, "a.safetensors")["arch"] == "sdxl"
    assert ll.infer_architecture({"modelspec.architecture": "flux-2-klein/base"}, "a.safetensors")["arch"] == "flux2_klein"
    assert ll.infer_architecture({}, "my_flux2_klein_style.safetensors")["arch"] == "flux2_klein"
    assert ll.infer_architecture({}, "add_detail_flux_v1.safetensors")["arch"] == "flux1"
    assert ll.infer_architecture({"ss_base_model_version": "zimage"}, "x.safetensors")["arch"] == "zimage"
    assert ll.infer_architecture({}, "anime_sd15.safetensors")["arch"] == "sd15"
    r = ll.infer_architecture({}, "mystery.safetensors", ["lora_unet_double_blocks_0.img_attn.qkv.lora_A.weight"])
    assert r["arch"] == "flux1" and r["confidence"] == "low"
    assert ll.infer_architecture({}, "mystery.safetensors", [])["arch"] == "unknown"


def test_scan_cards_readonly_and_prefs_persist(cfg, tmp_path):
    ldir = setup_loras(cfg, tmp_path)
    # SDXL LoRA：带 civitai.info + .sha256 + .preview.png
    p1 = ldir / "styles" / "ink_style_xl.safetensors"
    make_safetensors(p1, {"ss_base_model_version": "sdxl_base_v1-0", "ss_tag_frequency": json.dumps({"d": {"ink style": 10}})})
    (ldir / "styles" / "ink_style_xl.civitai.info").write_text(json.dumps({"id": 11, "modelId": 22, "name": "v1", "baseModel": "SDXL 1.0", "trainedWords": ["inkstyle", "sumi"]}), encoding="utf-8")
    (ldir / "styles" / "ink_style_xl.sha256").write_text("ABCDEF0123456789\n", encoding="utf-8")
    Image.new("RGB", (8, 8), (0, 0, 0)).save(ldir / "styles" / "ink_style_xl.preview.png")
    # FLUX.2 klein LoRA：无侧车
    p2 = ldir / "chars" / "lan_klein.safetensors"
    make_safetensors(p2, {"modelspec.architecture": "flux-2-klein/base"})
    # 非 LoRA 的杂项 safetensors 与坏文件
    (ldir / "broken.safetensors").write_bytes(b"junk")

    before = sorted(str(p.relative_to(ldir)) for p in ldir.rglob("*"))
    mtimes = {str(p): p.stat().st_mtime_ns for p in ldir.rglob("*") if p.is_file()}

    lib = ll.LoraLibrary(cfg)
    res = lib.scan()
    assert res["exists"] is True and res["count"] == 3 and res["readonly"] is True
    cards = {c["filename"]: c for c in res["items"]}
    c1 = cards["ink_style_xl.safetensors"]
    assert c1["architecture"] == "sdxl" and c1["triggers"] == ["inkstyle", "sumi"]
    assert c1["trigger_source"].startswith("civitai.info")
    assert c1["sidecars"]["civitai_info"] and c1["sidecars"]["sha256_file"] == "abcdef0123456789" and c1["sidecars"]["preview"]
    assert c1["civitai"]["model_id"] == 22 and "civitai.com/models/22" in c1["civitai"]["url"]
    assert c1["preview_url"] == f"/api/v2/loras/{c1['id']}/preview"
    c2 = cards["lan_klein.safetensors"]
    assert c2["architecture"] == "flux2_klein" and c2["triggers"] == [] and not c2["sidecars"]["preview"]
    c3 = cards["broken.safetensors"]
    assert c3["header_ok"] is False and c3["header_error"] and c3["architecture"] == "unknown"

    # 收藏 / 分类 / 权重 / 备注：写到数据目录的 lora_library.json，不碰 LoRA 目录
    upd = lib.update_prefs(c1["id"], {"favorite": True, "category": "画风", "weight": 5, "notes": "自制"})
    assert upd["favorite"] is True and upd["category"] == "画风" and upd["recommended_weight"] == 2.0 and upd["notes"] == "自制"
    persisted = cfg.data_dir / "lora_library.json"
    assert persisted.exists()
    lib2 = ll.LoraLibrary(cfg)
    assert lib2.get_card(c1["id"])["favorite"] is True
    assert lib2.update_prefs("nope", {"favorite": True}) is None

    # 只读铁律：LoRA 目录内容与 mtime 一字节都没变，也没多出文件
    after = sorted(str(p.relative_to(ldir)) for p in ldir.rglob("*"))
    assert before == after
    assert mtimes == {str(p): p.stat().st_mtime_ns for p in ldir.rglob("*") if p.is_file()}


def test_preview_prefers_same_name_image(cfg, tmp_path):
    ldir = setup_loras(cfg, tmp_path)
    p = ldir / "x.safetensors"
    make_safetensors(p, {})
    Image.new("RGB", (8, 8), (255, 0, 0)).save(ldir / "x.preview.png")
    Image.new("RGB", (8, 8), (0, 255, 0)).save(ldir / "x.png")
    assert ll.find_preview(p).name == "x.png"  # WebUI 约定：同名图优先于 .preview.*
    (ldir / "x.png").unlink()
    assert ll.find_preview(p).name == "x.preview.png"
    (ldir / "x.preview.png").unlink()
    Image.new("RGB", (8, 8), (0, 0, 255)).save(ldir / "x.preview.webp")
    assert ll.find_preview(p).name == "x.preview.webp"


def test_validate_stack_blocks_cross_architecture(cfg, tmp_path):
    ldir = setup_loras(cfg, tmp_path)
    make_safetensors(ldir / "sdxl_style.safetensors", {"ss_base_model_version": "sdxl_base_v1-0"})
    make_safetensors(ldir / "klein_style.safetensors", {"modelspec.architecture": "flux-2-klein/base"})
    make_safetensors(ldir / "mystery.safetensors", {}, tensor_names=("weird_tensor.weight",))
    lib = ll.LoraLibrary(cfg)
    lib.scan()
    # SDXL 套 FLUX.2 klein → 拦住
    r = lib.validate_stack([{"name": "sdxl_style.safetensors", "strength": 0.8}], "flux2_klein")
    assert r["ok"] is False and any("SDXL" in e for e in r["errors"])
    # 正确搭配通过
    r2 = lib.validate_stack([{"name": "klein_style.safetensors", "strength": 0.7}], "flux2_klein")
    assert r2["ok"] is True and r2["items"][0]["ok"] is True
    r3 = lib.validate_stack([{"name": "sdxl_style.safetensors", "strength": 0.7}], "sdxl")
    assert r3["ok"] is True
    # 未知架构：放行但警告；总强度超 1.6 警告
    r4 = lib.validate_stack([{"name": "mystery.safetensors", "strength": 1.0}, {"name": "klein_style.safetensors", "strength": 1.0}], "flux2_klein")
    assert r4["ok"] is True and any("架构未知" in w for w in r4["warnings"]) and any("总和" in w for w in r4["warnings"])
    # 卡片库没收录的名字：放行 + 警告
    r5 = lib.validate_stack([{"name": "not_in_lib.safetensors", "strength": 0.8}], "sdxl")
    assert r5["ok"] is True and any("未收录" in w or "不在" in w for w in r5["warnings"])


def test_multi_lora_workflows_chain_nodes_without_collisions():
    loras = [{"name": "a.safetensors", "strength": 0.8}, {"name": "b.safetensors", "strength": 0.5}, {"name": "c.safetensors", "strength": 0.3}]
    wf = build_sdxl_txt2img(checkpoint="sd_xl_base_1.0.safetensors", prompt="p", negative="n", width=1024, height=1024, seed=1, steps=20, cfg=5, sampler="dpmpp_2m", scheduler="karras", loras=loras, lora="legacy.safetensors", lora_strength=0.4)
    validate_workflow(wf)
    lora_nodes = [n for n in wf.values() if n["class_type"] == "LoraLoader"]
    assert len(lora_nodes) == 4  # 3 个 loras + 兼容的 legacy 单 lora
    assert [n["inputs"]["lora_name"] for n in lora_nodes] == ["a.safetensors", "b.safetensors", "c.safetensors", "legacy.safetensors"]
    ks = [n for n in wf.values() if n["class_type"] == "KSampler"][0]
    # 链尾节点（最后一个 LoraLoader）的输出接到 KSampler
    last_id = [k for k, v in wf.items() if v is lora_nodes[-1]][0]
    assert ks["inputs"]["model"] == [last_id, 0]
    assert wf[last_id]["inputs"]["model"] == [[k for k, v in wf.items() if v is lora_nodes[-2]][0], 0]
    # 关键：固定节点（CLIPTextEncode 等）没有被 LoRA 节点号覆盖
    assert sum(1 for n in wf.values() if n["class_type"] == "CLIPTextEncode") == 2
    refs = workflow_model_refs(wf)
    assert refs["lora"] == ["a.safetensors", "b.safetensors", "c.safetensors", "legacy.safetensors"]

    wf2 = build_flux2_txt2img(unet="u.safetensors", clip="c.safetensors", vae="v.safetensors", prompt="p", width=1024, height=1024, seed=2, loras=loras[:2])
    validate_workflow(wf2)
    m_nodes = [n for n in wf2.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert len(m_nodes) == 2 and all("strength_clip" not in n["inputs"] for n in m_nodes)
    assert sum(1 for n in wf2.values() if n["class_type"] == "KSampler") == 1
    assert sum(1 for n in wf2.values() if n["class_type"] == "CLIPTextEncode") == 1
    assert sum(1 for n in wf2.values() if n["class_type"] == "SaveImage") == 1
    assert workflow_model_refs(wf2)["lora"] == ["a.safetensors", "b.safetensors"]


class FakeComfyClient:
    def __init__(self, facade):
        self.facade = facade
        self.submitted = []

    async def submit(self, wf):
        self.submitted.append(wf)
        return f"p{len(self.submitted)}"

    async def wait(self, pid, **kw):
        return {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}, "status": {"status_str": "success", "completed": True}}

    async def upload_image(self, filename, data, subfolder="", overwrite=True):
        return f"{subfolder}/{filename}"

    async def view_bytes(self, filename, subfolder="", type="output"):
        return PNG_BYTES


class FakeComfy:
    def __init__(self):
        self.client = FakeComfyClient(self)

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
        return {"CheckpointLoaderSimple": ["sd_xl_base_1.0.safetensors"], "UNETLoader": ["flux-2-klein-4b-fp8.safetensors"], "CLIPLoader": ["qwen_3_4b.safetensors"], "VAELoader": ["flux2-vae.safetensors"]}.get(node_cls, [])


class FakeWangP:
    def available(self):
        return True


def _no_gpu():
    from app.vram import GpuMonitor

    def runner(cmd, **kw):
        raise FileNotFoundError()

    return GpuMonitor(runner=runner)


async def wait_job(jm, job, timeout=5.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.02)
    return job


async def test_job_blocks_sdxl_lora_on_flux_and_accepts_matching(cfg, tmp_path):
    ldir = setup_loras(cfg, tmp_path)
    make_safetensors(ldir / "sdxl_style.safetensors", {"ss_base_model_version": "sdxl_base_v1-0"})
    make_safetensors(ldir / "klein_style.safetensors", {"modelspec.architecture": "flux-2-klein/base"})
    comfy = FakeComfy()
    jm = JobManager(cfg, comfy, FakeWangP(), GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _no_gpu())
    # realistic 模板 = flux2_klein：套 SDXL LoRA 必须被拦住（不出图、明确中文报错）
    job = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "loras": [{"name": "sdxl_style.safetensors", "strength": 0.8}], "seed": 1})
    await wait_job(jm, job)
    assert job.status == "failed" and "架构不匹配" in job.error and "SDXL" in job.error
    assert len(comfy.client.submitted) == 0
    # 匹配的 FLUX.2 klein LoRA 正常走工作流，两个 LoRA 都进 LoraLoaderModelOnly
    job2 = jm.submit_image({"template_id": "realistic", "prompt": "a cat", "loras": [{"name": "klein_style.safetensors", "strength": 0.7}, {"name": "klein_b.safetensors", "strength": 0.3}], "seed": 2})
    await wait_job(jm, job2)
    assert job2.status == "done", job2.error
    wf = comfy.client.submitted[0]
    nodes = [n for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly"]
    assert [n["inputs"]["lora_name"] for n in nodes] == ["klein_style.safetensors", "klein_b.safetensors"]
    assert job2.params["loras"][0]["name"] == "klein_style.safetensors"
    # 旧单 lora 字段仍兼容（v4.3.0：anime 已改用 FLUX.2/3 Klein，配 klein LoRA 走 LoraLoaderModelOnly）
    job3 = jm.submit_image({"template_id": "anime", "prompt": "1girl", "lora": "klein_style.safetensors", "lora_strength": 0.6, "seed": 3})
    await wait_job(jm, job3)
    assert job3.status == "done", job3.error
    wf3 = comfy.client.submitted[1]
    assert any(n["class_type"] == "LoraLoaderModelOnly" and n["inputs"]["lora_name"] == "klein_style.safetensors" for n in wf3.values())


def test_lora_api_endpoints(cfg, tmp_path):
    ldir = setup_loras(cfg, tmp_path)
    make_safetensors(ldir / "ink_style_xl.safetensors", {"ss_base_model_version": "sdxl_base_v1-0"})
    Image.new("RGB", (8, 8), (0, 0, 0)).save(ldir / "ink_style_xl.preview.png")
    make_safetensors(ldir / "klein.safetensors", {"modelspec.architecture": "flux-2-klein/base"})
    ctx = AppContext(cfg)
    client = TestClient(create_app(cfg, ctx))
    r = client.get("/api/v2/loras")
    assert r.status_code == 200 and r.json()["count"] == 2 and r.json()["exists"] is True
    items = r.json()["items"]
    ink = [c for c in items if c["name"] == "ink_style_xl"][0]
    r = client.get(f"/api/v2/loras/{ink['id']}/preview")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/png")
    assert client.get("/api/v2/loras/deadbeef0000/preview").status_code == 404
    r = client.post(f"/api/v2/loras/{ink['id']}/prefs", json={"favorite": True, "category": "画风", "weight": 0.65})
    assert r.status_code == 200 and r.json()["favorite"] is True and r.json()["recommended_weight"] == 0.65
    assert client.get("/api/v2/loras?favorite=true").json()["count"] == 1
    assert client.get("/api/v2/loras?arch=flux2_klein").json()["count"] == 1
    assert client.get("/api/v2/loras?q=ink").json()["count"] == 1
    # 校验接口：template_id 会翻成引擎
    r = client.post("/api/v2/loras/validate-stack", json={"loras": [{"name": "ink_style_xl.safetensors", "strength": 0.8}], "template_id": "realistic"})
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["engine"] == "flux2_klein"
    r = client.post("/api/v2/loras/validate-stack", json={"loras": [{"name": "ink_style_xl.safetensors", "strength": 0.8}], "template_id": "anime"})
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["engine"] == "flux2_klein"
    assert client.post("/api/v2/loras/validate-stack", json={"loras": [], "engine": "nope"}).status_code == 400
    assert client.post("/api/v2/loras/rescan").status_code == 200
