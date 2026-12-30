import pytest

from app.templates import (
    MODEL_FACTS,
    TEMPLATES,
    auto_tune_for_checkpoint,
    effective_params,
    get_aspect,
    get_template,
    list_templates,
    required_model_files,
)
from app.workflows import (
    WorkflowError,
    build_flux2_img2img,
    build_flux2_txt2img,
    build_sdxl_img2img,
    build_sdxl_inpaint,
    build_sdxl_txt2img,
    build_upscale,
    validate_workflow,
    workflow_model_refs,
)


def test_five_templates():
    ids = [t["id"] for t in TEMPLATES]
    assert ids == ["realistic", "anime", "ecommerce", "guofeng", "cinematic"]
    assert len(list_templates()) == 5
    names = {t["name"] for t in list_templates()}
    assert names == {"写实人像", "二次元", "电商产品", "国风", "电影感"}
    for t in list_templates():
        assert t["steps"] > 0 and t["cfg"] > 0 and t["sampler"] and t["aspects"]
        assert t["model_key"] in MODEL_FACTS
    # 写实用 FLUX.2 klein 4B（Apache-2.0）
    assert get_template("realistic")["model_key"] == "flux2_klein_4b"
    assert MODEL_FACTS["flux2_klein_4b"]["license"] == "Apache-2.0"
    assert MODEL_FACTS["realesrgan_x4plus"]["license"].startswith("BSD-3")
    assert "CC BY-NC-SA" in MODEL_FACTS["4x_ultrasharp"]["license"]


def test_aspects_and_effective_params():
    t = get_template("realistic")
    assert get_aspect(t, "1:1") == (1024, 1024)
    assert get_aspect(t, "2:3") == (832, 1216)
    assert get_aspect(t, "不存在的比例") == tuple(t["aspects"][t["default_aspect"]])
    p = effective_params(t)
    assert p["steps"] == 4 and p["cfg"] == 1.0 and p["sampler"] == "euler"
    # 偏好记忆覆盖默认
    p2 = effective_params(t, preferred={"steps": 6, "cfg": 1.5, "aspect": "16:9"}, overrides={"seed": 1, "steps": 8})
    assert p2["steps"] == 8 and p2["cfg"] == 1.5
    assert p2["width"] == 1344 and p2["height"] == 768
    # overrides 里的 None 不覆盖
    p3 = effective_params(t, overrides={"steps": None, "aspect": "3:4"})
    assert p3["steps"] == 4 and p3["height"] == 1152


def test_auto_tune_for_distilled_checkpoint():
    p = auto_tune_for_checkpoint("sdxl_lightning_8step.safetensors", {"steps": 30, "cfg": 6.0})
    assert p["steps"] == 8 and p["cfg"] == 2.0
    assert "蒸馏" in p["_auto_tune"]
    p2 = auto_tune_for_checkpoint("sd_xl_base_1.0.safetensors", {"steps": 28, "cfg": 5.5})
    assert p2 == {"steps": 28, "cfg": 5.5}


def test_required_model_files_override(cfg):
    cfg.set("comfyui.model_files.sdxl_checkpoint", "my_sdxl.safetensors")
    cfg.set("comfyui.model_files.flux_klein_unet", "my_klein4b.safetensors")
    # v4.3.0：anime 模板已改用 FLUX.2/3 Klein；SDXL 仅保留旧配置兼容路径
    req_sdxl = required_model_files({"id": "legacy_sdxl", "engine": "sdxl", "model_key": "sdxl_base"}, cfg)
    assert req_sdxl[0]["filename"] == "my_sdxl.safetensors"
    assert req_sdxl[0]["folder"] == "checkpoints"
    req_anime = required_model_files(get_template("anime"), cfg)
    assert {r["role"] for r in req_anime} == {"unet", "clip", "vae"}
    req_flux = required_model_files(get_template("realistic"), cfg)
    roles = {r["role"]: r for r in req_flux}
    assert roles["unet"]["filename"] == "my_klein4b.safetensors"
    assert roles["unet"]["folder"] == "diffusion_models"
    assert roles["clip"]["filename"] == "qwen_3_4b.safetensors"
    assert roles["vae"]["folder"] == "vae"


def test_sdxl_txt2img_workflow():
    wf = build_sdxl_txt2img(checkpoint="sd_xl_base_1.0.safetensors", prompt="a cat", negative="bad", width=1024, height=1024, seed=7, steps=28, cfg=5.5, sampler="dpmpp_2m", scheduler="karras", lora="style.safetensors")
    validate_workflow(wf)
    classes = {n["class_type"] for n in wf.values()}
    assert {"CheckpointLoaderSimple", "LoraLoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"} <= classes
    ks = [n for n in wf.values() if n["class_type"] == "KSampler"][0]
    assert ks["inputs"]["steps"] == 28 and ks["inputs"]["seed"] == 7 and ks["inputs"]["sampler_name"] == "dpmpp_2m"
    assert ks["inputs"]["model"] == ["2", 0]  # 经过 LoraLoader
    refs = workflow_model_refs(wf)
    assert refs["checkpoint"] == ["sd_xl_base_1.0.safetensors"] and refs["lora"] == ["style.safetensors"]


def test_sdxl_tiled_vae_and_img2img_inpaint():
    wf = build_sdxl_txt2img(checkpoint="c.safetensors", prompt="p", negative="", width=512, height=512, seed=1, steps=10, cfg=5, sampler="euler", scheduler="normal", tiled_vae=True)
    assert any(n["class_type"] == "VAEDecodeTiled" for n in wf.values())
    i2i = build_sdxl_img2img(checkpoint="c.safetensors", image_name="lvstudio/in.png", prompt="p", negative="", seed=1, steps=10, cfg=5, sampler="euler", scheduler="normal", denoise=0.55)
    validate_workflow(i2i)
    ks = [n for n in i2i.values() if n["class_type"] == "KSampler"][0]
    assert ks["inputs"]["denoise"] == 0.55
    assert any(n["class_type"] == "VAEEncode" for n in i2i.values())
    inp = build_sdxl_inpaint(checkpoint="c.safetensors", image_name="in.png", mask_name="mask.png", prompt="p", negative="", seed=1, steps=10, cfg=5, sampler="euler", scheduler="normal")
    validate_workflow(inp)
    assert any(n["class_type"] == "VAEEncodeForInpaint" for n in inp.values())


def test_upscale_workflow():
    wf = build_upscale(image_name="a.png", upscale_model="RealESRGAN_x4plus.pth")
    assert workflow_model_refs(wf)["upscale"] == ["RealESRGAN_x4plus.pth"]
    assert {n["class_type"] for n in wf.values()} == {"LoadImage", "UpscaleModelLoader", "ImageUpscaleWithModel", "SaveImage"}


def test_flux2_workflows():
    wf = build_flux2_txt2img(unet="flux-2-klein-4b-fp8.safetensors", clip="qwen_3_4b.safetensors", vae="flux2-vae.safetensors", prompt="a photo", width=1024, height=1024, seed=3, steps=4, cfg=1.0)
    validate_workflow(wf)
    cl = [n for n in wf.values() if n["class_type"] == "CLIPLoader"][0]
    assert cl["inputs"]["type"] == "flux2"  # 必须是 flux2，不是 flux
    assert cl["inputs"]["clip_name"] == "qwen_3_4b.safetensors"
    assert any(n["class_type"] == "EmptyFlux2LatentImage" for n in wf.values())
    assert any(n["class_type"] == "ConditioningZeroOut" for n in wf.values())
    refs = workflow_model_refs(wf)
    assert refs["unet"] == ["flux-2-klein-4b-fp8.safetensors"] and refs["vae"] == ["flux2-vae.safetensors"]
    i2i = build_flux2_img2img(unet="u", clip="c", vae="v", image_name="in.png", prompt="p", seed=1)
    validate_workflow(i2i)
    assert any(n["class_type"] == "VAEEncode" for n in i2i.values())


def test_validate_workflow_rejects_broken():
    with pytest.raises(WorkflowError):
        validate_workflow({})
    with pytest.raises(WorkflowError):
        validate_workflow({"1": {"class_type": "SaveImage", "inputs": {"images": ["99", 0]}}})
    with pytest.raises(WorkflowError):
        validate_workflow({"1": {"class_type": "LoadImage", "inputs": {"image": "a"}}})  # 没有 SaveImage
