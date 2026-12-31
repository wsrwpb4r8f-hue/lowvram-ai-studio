"""ComfyUI API-format 工作流构造器（SDXL 标准节点 + FLUX.2 klein 核心节点）。

- SDXL 图（CheckpointLoaderSimple / CLIPTextEncode / EmptyLatentImage / KSampler /
  VAEDecode / VAEDecodeTiled / LoadImage / VAEEncode / VAEEncodeForInpaint /
  UpscaleModelLoader / ImageUpscaleWithModel / SaveImage / LoraLoader）均为 ComfyUI 官方核心节点，
  节点名与输入名依据 ComfyUI 源码与 docs.comfy.org 教程。
- FLUX.2 klein 图依据 ComfyUI 官方教程 https://docs.comfy.org/tutorials/flux/flux-2-klein 与
  comfy.org catalog 示例（UNETLoader → CLIPLoader(type=flux2) → EmptyFlux2LatentImage →
  Flux2Scheduler / KSampler → VAEDecode → SaveImage）。
- 所有真实执行路径未在本沙盒实测：界面标「未验证，等本机实测」。
"""
from __future__ import annotations

from typing import Any


class WorkflowError(ValueError):
    pass


def _node(cls: str, **inputs: Any) -> dict:
    return {"class_type": cls, "inputs": inputs}


def _next_id(prompt: dict) -> str:
    numeric = [int(k) for k in prompt.keys() if str(k).isdigit()]
    return str((max(numeric) if numeric else 0) + 1)


def _lora_id(prompt: dict) -> str:
    """LoRA 链节点号：优先用 SDXL v0.1 的 2 号（保持兼容）；否则从 11 起找空位，避开主图固定节点 1..10。"""
    used = {str(k) for k in prompt.keys()}
    if "2" not in used:
        return "2"
    n = 11
    while str(n) in used:
        n += 1
    return str(n)


def add_lora(prompt: dict, model_ref: list, clip_ref: list, lora_name: str, strength: float = 0.7) -> tuple[list, list]:
    """在现有图上叠加一个 LoraLoader（SDXL 常用：MODEL + CLIP），返回新的 model/clip 引用。"""
    nid = _lora_id(prompt)
    prompt[nid] = _node(
        "LoraLoader",
        model=model_ref,
        clip=clip_ref,
        lora_name=lora_name,
        strength_model=float(strength),
        strength_clip=float(strength),
    )
    return [nid, 0], [nid, 1]


def add_lora_model_only(prompt: dict, model_ref: list, lora_name: str, strength: float = 0.8) -> list:
    """只改 diffusion 模型的 LoRA（FLUX / 视频类 LoRA 多为 model-only，ComfyUI 核心节点 LoraLoaderModelOnly）。"""
    nid = _lora_id(prompt)
    prompt[nid] = _node("LoraLoaderModelOnly", model=model_ref, lora_name=lora_name, strength_model=float(strength))
    return [nid, 0]


def normalize_loras(loras: list[dict] | None, lora: str | None = None, lora_strength: float = 0.7) -> list[dict]:
    """合并 v2 的 loras 列表与 v0.1 的单个 lora 参数，去重限流。"""
    out: list[dict] = []
    seen: set[str] = set()
    for item in loras or []:
        if isinstance(item, str):
            name, raw_strength = item, 0.8
        elif isinstance(item, dict):
            name, raw_strength = str(item.get("name") or item.get("lora") or ""), item.get("strength", item.get("weight", 0.8))
        else:
            continue
        try:
            strength = float(raw_strength)
        except (TypeError, ValueError):
            strength = 0.8
        name = name.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "strength": round(max(0.0, min(2.0, strength)), 3)})
    if lora and lora not in seen:
        try:
            ls = float(lora_strength)
        except (TypeError, ValueError):
            ls = 0.7
        out.append({"name": lora, "strength": round(max(0.0, min(2.0, ls)), 3)})
    return out


# ============================ SDXL ============================
def build_sdxl_txt2img(
    *,
    checkpoint: str,
    prompt: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    filename_prefix: str = "LVStudio",
    lora: str | None = None,
    lora_strength: float = 0.7,
    loras: list[dict] | None = None,
    tiled_vae: bool = False,
) -> dict:
    p: dict[str, Any] = {
        "1": _node("CheckpointLoaderSimple", ckpt_name=checkpoint),
    }
    model_ref, clip_ref = ["1", 0], ["1", 1]
    for it in normalize_loras(loras, lora, lora_strength):
        model_ref, clip_ref = add_lora(p, model_ref, clip_ref, it["name"], it["strength"])
    p["3"] = _node("CLIPTextEncode", text=prompt, clip=clip_ref)
    p["4"] = _node("CLIPTextEncode", text=negative or "", clip=clip_ref)
    p["5"] = _node("EmptyLatentImage", width=int(width), height=int(height), batch_size=1)
    p["6"] = _node(
        "KSampler",
        model=model_ref,
        positive=["3", 0],
        negative=["4", 0],
        latent_image=["5", 0],
        seed=int(seed),
        steps=int(steps),
        cfg=float(cfg),
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=1.0,
    )
    if tiled_vae:
        p["7"] = _node("VAEDecodeTiled", samples=["6", 0], vae=["1", 2], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
    else:
        p["7"] = _node("VAEDecode", samples=["6", 0], vae=["1", 2])
    p["8"] = _node("SaveImage", filename_prefix=filename_prefix, images=["7", 0])
    # 清理未被引用的 Lora 节点之外的编号冲突（节点号 2 留给 LoRA）
    validate_workflow(p)
    return p


def build_sdxl_img2img(
    *,
    checkpoint: str,
    image_name: str,
    prompt: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    denoise: float = 0.6,
    filename_prefix: str = "LVStudio_i2i",
    lora: str | None = None,
    lora_strength: float = 0.7,
    loras: list[dict] | None = None,
    tiled_vae: bool = False,
) -> dict:
    p: dict[str, Any] = {"1": _node("CheckpointLoaderSimple", ckpt_name=checkpoint)}
    model_ref, clip_ref = ["1", 0], ["1", 1]
    for it in normalize_loras(loras, lora, lora_strength):
        model_ref, clip_ref = add_lora(p, model_ref, clip_ref, it["name"], it["strength"])
    p["3"] = _node("CLIPTextEncode", text=prompt, clip=clip_ref)
    p["4"] = _node("CLIPTextEncode", text=negative or "", clip=clip_ref)
    p["5"] = _node("LoadImage", image=image_name)
    p["6"] = _node("VAEEncode", pixels=["5", 0], vae=["1", 2])
    p["7"] = _node(
        "KSampler",
        model=model_ref,
        positive=["3", 0],
        negative=["4", 0],
        latent_image=["6", 0],
        seed=int(seed),
        steps=int(steps),
        cfg=float(cfg),
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=float(denoise),
    )
    if tiled_vae:
        p["8"] = _node("VAEDecodeTiled", samples=["7", 0], vae=["1", 2], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
    else:
        p["8"] = _node("VAEDecode", samples=["7", 0], vae=["1", 2])
    p["9"] = _node("SaveImage", filename_prefix=filename_prefix, images=["8", 0])
    validate_workflow(p)
    return p


def build_sdxl_inpaint(
    *,
    checkpoint: str,
    image_name: str,
    mask_name: str,
    prompt: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler: str,
    scheduler: str,
    denoise: float = 1.0,
    grow_mask_by: int = 6,
    filename_prefix: str = "LVStudio_inpaint",
    tiled_vae: bool = False,
) -> dict:
    """局部重绘：LoadImage(mask) 的 MASK 输出作为遮罩（遮罩图白色=重绘区）。"""
    p: dict[str, Any] = {"1": _node("CheckpointLoaderSimple", ckpt_name=checkpoint)}
    p["3"] = _node("CLIPTextEncode", text=prompt, clip=["1", 1])
    p["4"] = _node("CLIPTextEncode", text=negative or "", clip=["1", 1])
    p["5"] = _node("LoadImage", image=image_name)
    p["6"] = _node("LoadImage", image=mask_name)
    p["7"] = _node("VAEEncodeForInpaint", pixels=["5", 0], vae=["1", 2], mask=["6", 1], grow_mask_by=int(grow_mask_by))
    p["8"] = _node(
        "KSampler",
        model=["1", 0],
        positive=["3", 0],
        negative=["4", 0],
        latent_image=["7", 0],
        seed=int(seed),
        steps=int(steps),
        cfg=float(cfg),
        sampler_name=sampler,
        scheduler=scheduler,
        denoise=1.0,
    )
    if tiled_vae:
        p["9"] = _node("VAEDecodeTiled", samples=["8", 0], vae=["1", 2], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)
    else:
        p["9"] = _node("VAEDecode", samples=["8", 0], vae=["1", 2])
    p["10"] = _node("SaveImage", filename_prefix=filename_prefix, images=["9", 0])
    validate_workflow(p)
    return p


def build_upscale(*, image_name: str, upscale_model: str, filename_prefix: str = "LVStudio_up") -> dict:
    """放大修复（模型无关：任何已保存图片都能放大）。"""
    p = {
        "1": _node("LoadImage", image=image_name),
        "2": _node("UpscaleModelLoader", model_name=upscale_model),
        "3": _node("ImageUpscaleWithModel", upscale_model=["2", 0], image=["1", 0]),
        "4": _node("SaveImage", filename_prefix=filename_prefix, images=["3", 0]),
    }
    validate_workflow(p)
    return p


# ============================ FLUX.2 [klein] ============================
# v4.1.0：ComfyUI 的 CLIPLoader.type 要跟着模型家族走，而不是写死 flux2。
# 真机实测（RTX 5070 8GB，41 秒出图）：flux3-image-klein-int8-convrot + qwen3vl_4b_int8_convrot
# 必须用 type="flux3"；老的 FLUX.2 klein 4B（flux-2-klein-4b + qwen_3_4b）继续用 type="flux2"。
FLUX3_CLIP_TOKENS = ("flux3", "flux-3", "flux_3", "qwen3vl", "qwen3-vl", "qwen3_vl")
FLUX3_KLEIN_DEFAULT_STEPS = 16
FLUX2_KLEIN_DEFAULT_STEPS = 4


def detect_flux_clip_type(unet: str = "", clip: str = "") -> str:
    """根据模型/文本编码器文件名判定 CLIPLoader.type：flux3 系返回 "flux3"，否则 "flux2"。"""
    hay = f"{unet or ''} {clip or ''}".lower()
    if any(tok in hay for tok in FLUX3_CLIP_TOKENS):
        return "flux3"
    return "flux2"


def default_klein_steps(unet: str = "", clip: str = "") -> int:
    """Klein 家族推荐默认步数：flux3 蒸馏模型 16 步，flux2 4B 老模型 4 步（用户仍可手动改）。"""
    return FLUX3_KLEIN_DEFAULT_STEPS if detect_flux_clip_type(unet, clip) == "flux3" else FLUX2_KLEIN_DEFAULT_STEPS


def build_flux2_txt2img(
    *,
    unet: str,
    clip: str,
    vae: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int | None = None,
    cfg: float = 1.0,
    filename_prefix: str = "LVStudio_flux2",
    loras: list[dict] | None = None,
    tiled_vae: bool = False,
) -> dict:
    if steps is None:
        steps = default_klein_steps(unet, clip)
    clip_type = detect_flux_clip_type(unet, clip)
    p: dict[str, Any] = {
        "1": _node("UNETLoader", unet_name=unet, weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name=clip, type=clip_type, device="default"),
        "3": _node("VAELoader", vae_name=vae),
        "4": _node("CLIPTextEncode", text=prompt, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("EmptyFlux2LatentImage", width=int(width), height=int(height), batch_size=1),
    }
    model_ref = ["1", 0]
    for it in normalize_loras(loras):
        # FLUX 系 LoRA 多为 model-only（不碰文本编码器，避免 strength_clip 引发 CLIP 形状不匹配）
        model_ref = add_lora_model_only(p, model_ref, it["name"], it["strength"])
    p.update({
        "7": _node(
            "KSampler",
            model=model_ref,
            positive=["4", 0],
            negative=["5", 0],
            latent_image=["6", 0],
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name="euler",
            scheduler="simple",
            denoise=1.0,
        ),
        "8": _node("VAEDecode", samples=["7", 0], vae=["3", 0])
        if not tiled_vae
        else _node("VAEDecodeTiled", samples=["7", 0], vae=["3", 0], tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8),
        "9": _node("SaveImage", filename_prefix=filename_prefix, images=["8", 0]),
    })
    validate_workflow(p)
    return p


def build_flux2_img2img(
    *,
    unet: str,
    clip: str,
    vae: str,
    image_name: str,
    prompt: str,
    seed: int,
    steps: int | None = None,
    cfg: float = 1.0,
    denoise: float = 0.65,
    filename_prefix: str = "LVStudio_flux2_i2i",
    loras: list[dict] | None = None,
) -> dict:
    """FLUX.2/3 klein 图生图（实验性：VAEEncode→KSampler，未验证，等本机实测）。"""
    if steps is None:
        steps = default_klein_steps(unet, clip)
    clip_type = detect_flux_clip_type(unet, clip)
    p: dict[str, Any] = {
        "1": _node("UNETLoader", unet_name=unet, weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name=clip, type=clip_type, device="default"),
        "3": _node("VAELoader", vae_name=vae),
        "4": _node("CLIPTextEncode", text=prompt, clip=["2", 0]),
        "5": _node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": _node("LoadImage", image=image_name),
        "7": _node("VAEEncode", pixels=["6", 0], vae=["3", 0]),
    }
    model_ref = ["1", 0]
    for it in normalize_loras(loras):
        model_ref = add_lora_model_only(p, model_ref, it["name"], it["strength"])
    p.update({
        "8": _node(
            "KSampler",
            model=model_ref,
            positive=["4", 0],
            negative=["5", 0],
            latent_image=["7", 0],
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name="euler",
            scheduler="simple",
            denoise=float(denoise),
        ),
        "9": _node("VAEDecode", samples=["8", 0], vae=["3", 0]),
        "10": _node("SaveImage", filename_prefix=filename_prefix, images=["9", 0]),
    })
    validate_workflow(p)
    return p


def validate_workflow(prompt: dict) -> None:
    """基础结构校验：每个节点有 class_type/inputs，所有 [node_id, slot] 引用都指向存在的节点。"""
    if not isinstance(prompt, dict) or not prompt:
        raise WorkflowError("工作流为空")
    ids = set(prompt.keys())
    for nid, node in prompt.items():
        if not isinstance(node, dict) or "class_type" not in node or not isinstance(node.get("inputs"), dict):
            raise WorkflowError(f"节点 {nid} 结构不对（缺 class_type 或 inputs）")
        for key, val in node["inputs"].items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                if val[0] not in ids:
                    raise WorkflowError(f"节点 {nid}.{key} 引用了不存在的节点 {val[0]}")
    # 至少有一个输出节点（v4.3：视频工作流用 SaveVideo；图片仍用 SaveImage / SaveImageAdvanced）
    if not any(n.get("class_type") in ("SaveImage", "SaveImageAdvanced", "SaveVideo") for n in prompt.values()):
        raise WorkflowError("工作流缺少 SaveImage / SaveVideo 输出节点")


def workflow_model_refs(prompt: dict) -> dict[str, list[str]]:
    """从工作流里提取用到的模型文件名（用于缺失模型检查与记录）。"""
    refs: dict[str, list[str]] = {"checkpoint": [], "lora": [], "unet": [], "clip": [], "vae": [], "upscale": []}
    keymap = {
        "CheckpointLoaderSimple": ("ckpt_name", "checkpoint"),
        "LoraLoader": ("lora_name", "lora"),
        "LoraLoaderModelOnly": ("lora_name", "lora"),
        "UNETLoader": ("unet_name", "unet"),
        "CLIPLoader": ("clip_name", "clip"),
        "VAELoader": ("vae_name", "vae"),
        "UpscaleModelLoader": ("model_name", "upscale"),
        "UnetLoaderGGUF": ("unet_name", "unet"),
        "CLIPLoaderGGUF": ("clip_name", "clip"),
    }
    for node in prompt.values():
        cls = node.get("class_type")
        if cls in keymap:
            fieldname, bucket = keymap[cls]
            val = node.get("inputs", {}).get(fieldname)
            if val and val not in refs[bucket]:
                refs[bucket].append(val)
    return refs


# ============================ FLUX.2 klein 4B · GGUF ============================
def build_flux2_gguf_txt2img(
    *,
    unet_gguf: str,
    clip: str,
    vae: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int | None = None,
    cfg: float = 1.0,
    filename_prefix: str = "LVStudio_flux2gguf",
    loras: list[dict] | None = None,
    clip_gguf: bool = False,
) -> dict:
    """FLUX.2 klein 4B 的 GGUF 工作流（ComfyUI-GGUF，city96，Apache-2.0）。

    - ``UnetLoaderGGUF``：官方节点只有 ``unet_name`` 一个必填输入（读 ``diffusion_models`` / ``unet``
      目录，见 city96/ComfyUI-GGUF ``nodes.py``）；
    - 文本编码器：``.gguf`` 用 ``CLIPLoaderGGUF(clip_name, type)``，``.safetensors`` 用核心
      ``CLIPLoader(clip_name, type="flux2", device)``（GGUF 加载器也能读 safetensors，但两者不能混用 scaled FP8）；
    - 采样：euler + simple、CFG 1.0、4 步（klein 蒸馏档），负向 ``ConditioningZeroOut``。
    未验证，等本机实测。
    """
    if steps is None:
        steps = default_klein_steps(unet_gguf, clip)
    clip_type = detect_flux_clip_type(unet_gguf, clip)
    p: dict[str, Any] = {
        "1": _node("UnetLoaderGGUF", unet_name=unet_gguf),
    }
    if clip_gguf:
        p["2"] = _node("CLIPLoaderGGUF", clip_name=clip, type=clip_type)
    else:
        p["2"] = _node("CLIPLoader", clip_name=clip, type=clip_type, device="default")
    p["3"] = _node("VAELoader", vae_name=vae)
    p["4"] = _node("CLIPTextEncode", text=prompt, clip=["2", 0])
    p["5"] = _node("ConditioningZeroOut", conditioning=["4", 0])
    p["6"] = _node("EmptyFlux2LatentImage", width=int(width), height=int(height), batch_size=1)
    model_ref = ["1", 0]
    for it in normalize_loras(loras):
        model_ref = add_lora_model_only(p, model_ref, it["name"], it["strength"])
    p.update(
        {
            "7": _node(
                "KSampler",
                model=model_ref,
                positive=["4", 0],
                negative=["5", 0],
                latent_image=["6", 0],
                seed=int(seed),
                steps=int(steps),
                cfg=float(cfg),
                sampler_name="euler",
                scheduler="simple",
                denoise=1.0,
            ),
            "8": _node("VAEDecode", samples=["7", 0], vae=["3", 0]),
            "9": _node("SaveImage", filename_prefix=filename_prefix, images=["8", 0]),
        }
    )
    validate_workflow(p)
    return p


# ============================ Z-Image Turbo（NVFP4） ============================
def build_zimage_turbo_txt2img(
    *,
    unet: str,
    clip: str,
    vae: str,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    seed: int = 0,
    steps: int = 8,
    cfg: float = 1.0,
    shift: float = 3.0,
    weight_dtype: str = "default",
    filename_prefix: str = "LVStudio_zimage",
) -> dict:
    """Z-Image Turbo 工作流（官方模板结构，docs.comfy.org 2026-12-24）。

    关键点（很容易配错）：
    - ``CLIPLoader.type`` 必须是 ``lumina2``（没有 ``z_image`` 类型）；
    - 必须串 ``ModelSamplingAuraFlow(shift=3.0)``，否则采样不收敛；
    - 潜空间用 ``EmptySD3LatentImage``（不是 ``EmptyFlux2LatentImage``）；
    - ``KSampler``：8 步、CFG 1.0、``res_multistep`` + ``simple``，负向 ``ConditioningZeroOut``；
    - NVFP4 是 RTX 50 系（Blackwell）4-bit 格式，8GB 能否跑未验证，等本机实测。
    """
    p: dict[str, Any] = {
        "1": _node("UNETLoader", unet_name=unet, weight_dtype=weight_dtype),
        "2": _node("ModelSamplingAuraFlow", model=["1", 0], shift=float(shift)),
        "3": _node("CLIPLoader", clip_name=clip, type="lumina2", device="default"),
        "4": _node("VAELoader", vae_name=vae),
        "5": _node("CLIPTextEncode", text=prompt, clip=["3", 0]),
        "6": _node("ConditioningZeroOut", conditioning=["5", 0]),
        "7": _node("EmptySD3LatentImage", width=int(width), height=int(height), batch_size=1),
        "8": _node(
            "KSampler",
            model=["2", 0],
            positive=["5", 0],
            negative=["6", 0],
            latent_image=["7", 0],
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name="res_multistep",
            scheduler="simple",
            denoise=1.0,
        ),
        "9": _node("VAEDecode", samples=["8", 0], vae=["4", 0]),
        "10": _node("SaveImage", filename_prefix=filename_prefix, images=["9", 0]),
    }
    validate_workflow(p)
    return p


# ============================ v4.3.0：Qwen-Image-Edit-2511（改图） ============================
def build_qwen_image_edit_2511(
    *,
    unet_gguf: str,
    clip: str,
    vae: str,
    image_name: str,
    prompt: str,
    negative: str = "",
    seed: int = 0,
    steps: int | None = None,
    cfg: float | None = None,
    extra_images: list[str] | None = None,
    filename_prefix: str = "LVStudio_qwen_edit",
    loras: list[dict] | None = None,
) -> dict:
    """Qwen-Image-Edit-2511 改图工作流（2026-12-31 真机跑通：#226）。

    节点链依据 docs.comfy.org（2026-12-24）与 comfy.org 模板：
    - ``UnetLoaderGGUF`` → ``ModelSamplingAuraFlow(shift=3.1)`` → ``CFGNorm(strength=1)``；
    - ``CLIPLoader(type="qwen_image")`` + ``VAELoader(qwen_image_vae)``；
    - ``ImageScaleToTotalPixels(lanczos, 1MP)`` 控显存；
    - 正/负 ``TextEncodeQwenImageEditPlus``（最多 image1/2/3）**都经过**
      ``FluxKontextMultiReferenceLatentMethod(index_timestep_zero)``，防串角色；
    - ``KSampler``：原版 20–40 步（默认 20，真机 20 步 / CFG 4 实测 313.74s 跑通）、CFG 3~4（默认 4.0）、
      euler + simple；严禁 CFG 1 或 7+。⚠️ 单张约 5 分钟、显存峰值约 7.6GB：运行时不要同开 WanGP / 游戏。
    """
    from .v43_presets import (
        QWEN_EDIT_2511_CFGNORM_STRENGTH,
        QWEN_EDIT_2511_REFERENCE_METHOD,
        QWEN_EDIT_2511_SHIFT,
        validate_qwen_edit_cfg,
        validate_qwen_edit_steps,
    )

    steps_v = validate_qwen_edit_steps(steps)
    cfg_v = validate_qwen_edit_cfg(cfg)
    extras = [str(x).strip() for x in (extra_images or []) if str(x).strip()]
    if len(extras) > 2:
        raise WorkflowError("Qwen-Image-Edit-2511 最多 3 张参考图（image1 + 最多 2 张额外参考图）")

    p: dict[str, Any] = {
        "1": _node("UnetLoaderGGUF", unet_name=unet_gguf),
        "2": _node("CLIPLoader", clip_name=clip, type="qwen_image", device="default"),
        "3": _node("VAELoader", vae_name=vae),
        "4": _node("LoadImage", image=image_name),
        "5": _node("ImageScaleToTotalPixels", image=["4", 0], upscale_method="lanczos", megapixels=1.0),
    }
    image_refs: dict[str, list] = {"image1": ["5", 0]}
    next_id = 40
    for i, img in enumerate(extras, start=2):
        load_id, scale_id = str(next_id), str(next_id + 1)
        next_id += 2
        p[load_id] = _node("LoadImage", image=img)
        p[scale_id] = _node("ImageScaleToTotalPixels", image=[load_id, 0], upscale_method="lanczos", megapixels=1.0)
        image_refs[f"image{i}"] = [scale_id, 0]

    model_ref = ["1", 0]
    for it in normalize_loras(loras):
        model_ref = add_lora_model_only(p, model_ref, it["name"], it["strength"])

    p["10"] = _node("ModelSamplingAuraFlow", model=model_ref, sampling="flow", shift=float(QWEN_EDIT_2511_SHIFT))
    p["11"] = _node("CFGNorm", model=["10", 0], pre_cfg=False, strength=float(QWEN_EDIT_2511_CFGNORM_STRENGTH))
    p["6"] = _node("VAEEncode", pixels=["5", 0], vae=["3", 0])
    p["12"] = _node("TextEncodeQwenImageEditPlus", clip=["2", 0], prompt=prompt, vae=["3", 0], **image_refs)
    p["13"] = _node(
        "FluxKontextMultiReferenceLatentMethod",
        conditioning=["12", 0],
        reference_latents_method=QWEN_EDIT_2511_REFERENCE_METHOD,
    )
    p["14"] = _node("TextEncodeQwenImageEditPlus", clip=["2", 0], prompt=negative or "", vae=["3", 0], **image_refs)
    p["15"] = _node(
        "FluxKontextMultiReferenceLatentMethod",
        conditioning=["14", 0],
        reference_latents_method=QWEN_EDIT_2511_REFERENCE_METHOD,
    )
    p["16"] = _node(
        "KSampler",
        model=["11", 0],
        positive=["13", 0],
        negative=["15", 0],
        latent_image=["6", 0],
        seed=int(seed),
        steps=int(steps_v),
        cfg=float(cfg_v),
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
    )
    p["17"] = _node("VAEDecode", samples=["16", 0], vae=["3", 0])
    p["18"] = _node("SaveImage", filename_prefix=filename_prefix, images=["17", 0])
    validate_workflow(p)
    return p


# ============================ v4.3.0：SeedVR2 3B 原生放大 ============================
def build_seedvr2_upscale(
    *,
    video_file: str,
    unet: str = "seedvr2_3b_int8_convrot.safetensors",
    vae: str = "seedvr2_ema_vae_fp16.safetensors",
    seed: int = 0,
    scale_multiplier: int = 2,
    chunking_mode: str = "auto",
    frames_per_chunk: int | None = None,
    color_correction_method: str | None = None,
    filename_prefix: str = "video/Upscaled_seedVR2",
) -> dict:
    """SeedVR2 3B 原生放大工作流（ComfyUI ≥ v0.28.0 内置节点，骨架未真机跑通）。

    锁死避坑：
    - ``KSampler`` 1 步 / CFG=1 / euler + simple / denoise 1.0；
    - ``VAEEncodeTiled``/``VAEDecodeTiled`` ``tile_size=512, overlap=128, temporal_size=64, temporal_overlap=8``；
    - ``SeedVR2TemporalChunk``（Split SeedVR2 Latent）默认 ``auto``；手动 ``frames_per_chunk`` 必须 4n+1；
    - ``SeedVR2PostProcessing``（Post-Process SeedVR2 Output）
      ``color_correction_method`` 强制默认 ``lab``（可选 ``wavelet``，不得为 ``none``）。
    """
    from .v43_presets import (
        SEEDVR2_TEMPORAL_OVERLAP,
        SEEDVR2_TEMPORAL_SIZE,
        SEEDVR2_TILE_OVERLAP,
        SEEDVR2_TILE_SIZE,
        choose_color_correction_method,
        seedvr2_chunk_inputs,
    )

    mode_inputs = seedvr2_chunk_inputs(chunking_mode, frames_per_chunk)
    cc = choose_color_correction_method(color_correction_method)
    mult = int(scale_multiplier)
    if mult < 1 or mult > 4:
        raise WorkflowError("SeedVR2 scale_multiplier 需要在 1–4 之间（官方模板默认 2）")

    p: dict[str, Any] = {
        "1": _node("LoadVideo", file=video_file),
        "2": _node("GetVideoComponents", video=["1", 0]),
        "3": _node(
            "ResizeImageMaskNode",
            input=["2", 0],
            resize_type="scale by multiplier",
            **{"resize_type.multiplier": mult},
            scale_method="lanczos",
        ),
        "4": _node("SeedVR2Preprocess", resized_images=["3", 0]),
        "5": _node("VAELoader", vae_name=vae),
        "6": _node("UNETLoader", unet_name=unet, weight_dtype="default"),
        "7": _node(
            "VAEEncodeTiled",
            pixels=["4", 0],
            vae=["5", 0],
            tile_size=SEEDVR2_TILE_SIZE,
            overlap=SEEDVR2_TILE_OVERLAP,
            temporal_size=SEEDVR2_TEMPORAL_SIZE,
            temporal_overlap=SEEDVR2_TEMPORAL_OVERLAP,
        ),
        "8": _node("SeedVR2TemporalChunk", latent=["7", 0], temporal_overlap=0, **mode_inputs),
        "9": _node("ComfySwitchNode", on_false=["7", 0], on_true=["8", 0], switch=True),
        "10": _node("SeedVR2Conditioning", model=["6", 0], vae_conditioning=["9", 0]),
        "11": _node(
            "KSampler",
            model=["6", 0],
            positive=["10", 0],
            negative=["10", 1],
            latent_image=["9", 0],
            seed=int(seed),
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            denoise=1.0,
        ),
        "12": _node("SeedVR2TemporalMerge", latents=["11", 0], temporal_overlap=["8", 1]),
        "13": _node("ComfySwitchNode", on_false=["11", 0], on_true=["12", 0], switch=True),
        "14": _node(
            "VAEDecodeTiled",
            samples=["13", 0],
            vae=["5", 0],
            tile_size=SEEDVR2_TILE_SIZE,
            overlap=SEEDVR2_TILE_OVERLAP,
            temporal_size=SEEDVR2_TEMPORAL_SIZE,
            temporal_overlap=SEEDVR2_TEMPORAL_OVERLAP,
        ),
        "15": _node(
            "SeedVR2PostProcessing",
            images=["14", 0],
            original_resized_images=["3", 0],
            color_correction_method=cc,
        ),
        "16": _node(
            "CreateVideo",
            images=["15", 0],
            audio=["2", 1],
            fps=["2", 2],
            bit_depth=["2", 3],
            chroma_subsampling="auto",
            codec="none",
            color_space="sRGB",
        ),
        "17": _node(
            "SaveVideo",
            filename_prefix=filename_prefix,
            format="auto",
            **{"format.codec": "auto"},
            video=["16", 0],
        ),
    }
    validate_workflow(p)
    return p


QWEN_EDIT_NODES = (
    "UnetLoaderGGUF",
    "ImageScaleToTotalPixels",
    "TextEncodeQwenImageEditPlus",
    "FluxKontextMultiReferenceLatentMethod",
    "CFGNorm",
    "ModelSamplingAuraFlow",
)
SEEDVR2_NODES = (
    "SeedVR2Preprocess",
    "SeedVR2Conditioning",
    "SeedVR2TemporalChunk",
    "SeedVR2TemporalMerge",
    "SeedVR2PostProcessing",
)

GGUF_NODES = ("UnetLoaderGGUF", "CLIPLoaderGGUF")
ZIMAGE_NODES = ("ModelSamplingAuraFlow", "EmptySD3LatentImage")


def required_node_classes(prompt: dict) -> list[str]:
    """工作流用到的、可能缺失的自定义/较新核心节点（供 /object_info 预检）。"""
    wanted = set(GGUF_NODES)
    return sorted({n.get("class_type") for n in prompt.values() if n.get("class_type") in wanted})
