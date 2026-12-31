"""5 大风格预置模板（按 8GB 显存调好）与模型来源/许可证说明。

所有模型均不随仓库分发、也不预下载；用户需按「模型中心 → 模型清单」自行下载。
模型事实来源（2026-12 查阅，部分 8GB 实机表现未验证，等本机实测）：
- FLUX.2 [klein] 4B：Apache-2.0，4 步蒸馏，FP8 约 4GB；官方标注 ~8.4–13GB VRAM 视精度而定；
  ComfyUI 文件：models/diffusion_models/flux-2-klein-4b-fp8.safetensors，
  text_encoders/qwen_3_4b.safetensors（4B 专用！9B 用 qwen_3_8b），vae/flux2-vae.safetensors。
  https://huggingface.co/black-forest-labs/FLUX.2-klein-4B
  https://docs.comfy.org/tutorials/flux/flux-2-klein
- FLUX.2 [klein] 9B / FLUX 3 Image Klein：非商用许可 / 显存需求高，8GB 不推荐。
- SDXL Base 1.0：CreativeML OpenRAIL++-M，~6.9GB fp16，8GB 甜点 ~1MP。
  **v4.3.0 起不再作为默认推荐**（宝宝本机已删除 SDXL 腾出 11.25GB）：默认模板与推荐列表全部改走
  FLUX.2/3 Klein；`MODEL_FACTS["sdxl_base"]` / `animagine_xl_4` / `sdxl_checkpoint` 保留作旧配置兼容，
  读取旧配置不报错，但不再出现在默认模板与推荐清单。
- RealESRGAN_x4plus.pth：BSD-3-Clause（可商用，默认放大模型）。
- 4x-UltraSharp：CC BY-NC-SA 4.0（非商用！不设为默认）。
"""
from __future__ import annotations

import copy
from typing import Any

# ---------------- 模型事实库（本地逻辑名 → 来源/许可证/大小/8GB 评级） ----------------
MODEL_FACTS: dict[str, dict[str, Any]] = {
    "flux2_klein_4b": {
        "label": "FLUX.2 [klein] 4B（FP8，蒸馏 4 步）",
        "engine": "flux2_klein",
        "files": {
            "unet": "flux-2-klein-4b-fp8.safetensors",
            "clip": "qwen_3_4b.safetensors",
            "vae": "flux2-vae.safetensors",
        },
        "folders": {"unet": "diffusion_models", "clip": "text_encoders", "vae": "vae"},
        "size": "FP8 约 4GB + Qwen3-4B 文本编码器（FP8 约 5.6GB）+ VAE 约 0.3GB；可换 GGUF Q4_K_M 约 2.6GB",
        "source": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
        "license": "Apache-2.0",
        "vram_8gb": "适合（FP8 量化本；官方 4B 蒸馏版约 8.4GB VRAM，8GB 笔记本建议开低显存/GGUF Q4 文本编码器，实测为准）",
        "vram_8gb_level": "recommended",
    },
    "sdxl_base": {
        "label": "SDXL Base 1.0（旧版兼容，非默认推荐）",
        "engine": "sdxl",
        "files": {"checkpoint": "sd_xl_base_1.0.safetensors"},
        "folders": {"checkpoint": "checkpoints"},
        "size": "约 6.9GB（fp16 .safetensors）",
        "source": "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
        "license": "CreativeML OpenRAIL++-M",
        "vram_8gb": "旧版兼容：约 1MP 分辨率（1024×1024 / 832×1216 等，batch=1，不开 Refiner）",
        "vram_8gb_level": "recommended",
        "legacy_compat": True,
        "recommended": False,
        "note": "v4.3.0 起不再作为默认模板/推荐模型；仅为旧配置与旧工作流保留兼容读取",
    },
    "animagine_xl_4": {
        "label": "Animagine XL 4.0（旧 SDXL 二次元底模，兼容保留）",
        "engine": "sdxl",
        "files": {"checkpoint": "animagine-xl-4.0.safetensors"},
        "folders": {"checkpoint": "checkpoints"},
        "size": "约 6.9GB",
        "source": "https://huggingface.co/cagliostrolab/animagine-xl-4.0",
        "license": "Fair AI Public License 1.0-SD（以其模型卡为准）",
        "vram_8gb": "旧版兼容（SDXL 同规格）",
        "vram_8gb_level": "recommended",
        "legacy_compat": True,
        "recommended": False,
        "note": "v4.3.0 起不再作为默认推荐",
    },
    "realesrgan_x4plus": {
        "label": "RealESRGAN x4plus（4 倍放大）",
        "engine": "upscale",
        "files": {"upscale": "RealESRGAN_x4plus.pth"},
        "folders": {"upscale": "upscale_models"},
        "size": "约 63.9MB",
        "source": "https://github.com/xinntao/Real-ESRGAN",
        "license": "BSD-3-Clause（可商用，默认推荐）",
        "vram_8gb": "适合（放大时逐块处理，8GB 足够）",
        "vram_8gb_level": "recommended",
        "note": ".pth 属 pickle 格式，下载时需二次确认；也可找同名 .safetensors 转换版",
    },
    "4x_ultrasharp": {
        "label": "4x-UltraSharp（4 倍锐化放大）",
        "engine": "upscale",
        "files": {"upscale": "4x-UltraSharp.pth"},
        "folders": {"upscale": "upscale_models"},
        "size": "约 63.9MB（.pth）/ 66.9MB（.safetensors）",
        "source": "https://huggingface.co/Kim2091/UltraSharp",
        "license": "CC BY-NC-SA 4.0（非商用！）",
        "vram_8gb": "适合（显存占用与 RealESRGAN 相当）",
        "vram_8gb_level": "caution",
        "note": "许可证为非商用（NC），商用模板不默认用它",
    },
    "minimax_h3_pruned": {
        "label": "MiniMax H3 FL2VA Pruned 20B（WanGP 视频模型）",
        "engine": "wangp",
        "files": {},
        "folders": {},
        "size": "由 WanGP 自动下载/管理（权重仓库 DeepBeepMeep/MiniMax-H3）；5 秒（124 帧）约 5–6GB 显存，15 秒 832×480 约 8–9GB（8GB 卡偏紧）",
        "source": "https://github.com/deepbeepmeep/WanGP （模型：https://huggingface.co/DeepBeepMeep/MiniMax-H3）",
        "license": "MiniMax H3 Community License Agreement（注意：LICENSE 的 Excluded Territories 列表与 docs/QA-about-License.md 存在地域条款不一致，商用前自行核对）",
        "vram_8gb": "5 秒短片段：可试（紧）；15 秒：8GB 卡偏紧，需低显存参数 --profile 4.5/5。未验证，等本机实测",
        "vram_8gb_level": "caution",
    },
}

ASPECTS_COMMON = {
    "1:1": [1024, 1024],
    "3:4": [896, 1152],
    "2:3": [832, 1216],
    "4:3": [1152, 896],
    "16:9": [1344, 768],
    "9:16": [768, 1344],
}

ASPECTS_SDXL = {
    "1:1": [1024, 1024],
    "3:4": [896, 1152],
    "2:3": [832, 1216],
    "4:3": [1152, 896],
    "16:9": [1152, 896],  # SDXL 在 8GB 上 16:9 用 1152x896 更稳（约 1MP）；更低可手动改
    "9:16": [768, 1344],
}

NEGATIVE_SDXL = "lowres, bad anatomy, bad hands, extra fingers, missing fingers, blurry, jpeg artifacts, worst quality, low quality, watermark, text, signature"

TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "realistic",
        "name": "写实人像",
        "icon": "👤",
        "tagline": "自然肤质 · 柔和光影 · 像真人照片",
        "desc": "用 FLUX.2 [klein] 4B 蒸馏版 4 步快速出写实人像，8GB 显存用 FP8 量化本 + 低于 1.5MP 分辨率。",
        "engine": "flux2_klein",
        "model_key": "flux2_klein_4b",
        "fallback_model_keys": [],
        "loras": [],
        "recommended_loras": [
            {"name": "人像细节增强 LoRA（可选，需与本模板底模同架构）", "strength": 0.6, "note": "不装也能用；装错底模会报形状不匹配"}
        ],
        "steps": 4,
        # v4.1.0：配上 FLUX.3 Klein（flux3 / qwen3vl）模型时推荐默认 16 步（用户仍可在界面改）
        "flux3_default_steps": 16,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "aspects": ASPECTS_COMMON,
        "default_aspect": "2:3",
        "quality_tags": "photorealistic portrait, natural skin texture, 85mm lens, soft window light, sharp focus, high detail",
        "negative": "",
        "recommend_upscale": False,
        "notes": "CFG 固定 1.0（蒸馏模型）；种子固定便于微调提示词。",
    },
    {
        "id": "anime",
        "name": "二次元",
        "icon": "🌸",
        "tagline": "干净线稿 · 鲜明色彩 · 日系插画",
        "desc": "FLUX.2 [klein] 4B 4 步出二次元插画（8GB 用 FP8 量化本 + 低于 1.5MP 分辨率）；换上 FLUX.3 Klein（flux3）模型时默认 16 步（真机对照定版：16 步约 8s，8 步快速档约 4s）。",
        "engine": "flux2_klein",
        "model_key": "flux2_klein_4b",
        "fallback_model_keys": [],
        "loras": [],
        "recommended_loras": [
            {"name": "动漫风格 LoRA（可选，需与 FLUX.2/3 Klein 同架构）", "strength": 0.7, "note": "在生成页「模型设置」里选已装的 LoRA"}
        ],
        "steps": 4,
        "flux3_default_steps": 16,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "aspects": ASPECTS_COMMON,
        "default_aspect": "2:3",
        "quality_tags": "clean anime illustration, crisp lineart, vibrant colors, delicate shading, soft natural lighting, detailed background, high quality",
        "negative": "",
        "recommend_upscale": False,
        "notes": "v4.3.0 起改用 FLUX.2/3 Klein 底模，不再依赖 SDXL；旧 SDXL 模型文件仅作兼容保留，不再是默认推荐。",
    },
    {
        "id": "ecommerce",
        "name": "电商产品",
        "icon": "🛍️",
        "tagline": "专业棚拍 · 干净背景 · 主图直出",
        "desc": "FLUX.2 [klein] 4B 4 步出图，1:1 主图 1024×1024；出图后可一键 4 倍放大修复（RealESRGAN，可商用）。",
        "engine": "flux2_klein",
        "model_key": "flux2_klein_4b",
        "fallback_model_keys": [],
        "loras": [],
        "recommended_loras": [],
        "steps": 4,
        "flux3_default_steps": 16,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "aspects": ASPECTS_COMMON,
        "default_aspect": "1:1",
        "quality_tags": "professional product photography, studio softbox lighting, clean minimal background, crisp details, commercial quality, high resolution",
        "negative": "",
        "recommend_upscale": True,
        "notes": "推荐开「自动放大修复」（默认放大模型 RealESRGAN_x4plus.pth，BSD-3-Clause 可商用）。",
    },
    {
        "id": "guofeng",
        "name": "国风",
        "icon": "🏮",
        "tagline": "水墨意境 · 工笔细节 · 东方审美",
        "desc": "FLUX.2 [klein] 4B 4 步出国风画面（水墨 / 工笔 / 汉服元素），可叠加你已装的国风 LoRA（可选）；flux3 模型默认 16 步（真机对照定版）。",
        "engine": "flux2_klein",
        "model_key": "flux2_klein_4b",
        "fallback_model_keys": [],
        "loras": [],
        "recommended_loras": [
            {"name": "国风/水墨/汉服 LoRA（可选，需与 FLUX.2/3 Klein 同架构）", "strength": 0.75, "note": "在生成页选已安装的 LoRA"}
        ],
        "steps": 4,
        "flux3_default_steps": 16,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "aspects": ASPECTS_COMMON,
        "default_aspect": "2:3",
        "quality_tags": "chinese traditional art style, guofeng, ink wash painting elements, elegant composition, hanfu, oriental aesthetics, soft diffused light, intricate details",
        "negative": "",
        "recommend_upscale": False,
        "notes": "v4.3.0 起改用 FLUX.2/3 Klein 底模，不再依赖 SDXL；没有国风 LoRA 也能出。",
    },
    {
        "id": "cinematic",
        "name": "电影感",
        "icon": "🎬",
        "tagline": "宽银幕 · 戏剧光 · 胶片颗粒",
        "desc": "FLUX.2 [klein] 4B 4 步，16:9 宽银幕 1344×768，强调镜头语言与调色。",
        "engine": "flux2_klein",
        "model_key": "flux2_klein_4b",
        "fallback_model_keys": [],
        "loras": [],
        "recommended_loras": [],
        "steps": 4,
        "flux3_default_steps": 16,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "aspects": {**ASPECTS_COMMON, "21:9": [1536, 656]},
        "default_aspect": "16:9",
        "quality_tags": "cinematic film still, anamorphic lens flare, dramatic lighting, volumetric fog, shallow depth of field, 35mm film grain, teal and orange color grading, epic composition",
        "negative": "",
        "recommend_upscale": False,
        "notes": "想要更长镜头可去「生视频」页用同一段提示词生成 5 秒视频。",
    },
]

TEMPLATES_BY_ID = {t["id"]: t for t in TEMPLATES}

# v4.3.0：flux3 默认步数已按 2026-12-31 真机 8/16/24 步对照定版（默认 16 步，8 步快速档，24 步无可见增益）。
for _t in TEMPLATES:
    _t["preset_status"] = "verified_real_device"
    _t["preset_note"] = (
        "已真机定版（2026-12-31 flux3 8/16/24 步对照）：默认 16 步（约 8s，质量优先），8 步为快速档（约 4s，真实生效）；"
        "24 步无可见增益，不推荐作默认。"
    )

# 蒸馏 SDXL（4–8 步）特征词，用于自动调参（仅旧 SDXL 兼容路径使用）
_DISTILLED_HINTS = ("lightning", "turbo", "hyper", "lcm", "distill", "flash", "schnell")


def list_templates() -> list[dict]:
    return copy.deepcopy(TEMPLATES)


def get_template(template_id: str) -> dict:
    if template_id not in TEMPLATES_BY_ID:
        raise KeyError(f"没有这个风格模板：{template_id}")
    return copy.deepcopy(TEMPLATES_BY_ID[template_id])


def get_aspect(template: dict, aspect: str) -> tuple[int, int]:
    aspects = template.get("aspects") or ASPECTS_COMMON
    if aspect in aspects:
        w, h = aspects[aspect]
        return int(w), int(h)
    return int(aspects.get(template.get("default_aspect", "1:1"), [1024, 1024])[0]), int(
        aspects.get(template.get("default_aspect", "1:1"), [1024, 1024])[1]
    )


def auto_tune_for_checkpoint(checkpoint_name: str, params: dict) -> dict:
    """自动调整：遇到 SDXL Lightning/Turbo 等蒸馏底模自动降步数降 CFG。"""
    out = dict(params)
    low = (checkpoint_name or "").lower()
    if any(h in low for h in _DISTILLED_HINTS):
        out["steps"] = min(int(out.get("steps", 8)), 8)
        out["cfg"] = min(float(out.get("cfg", 1.5)), 2.0)
        out["_auto_tune"] = "检测到蒸馏底模（Lightning/Turbo 类），步数降到 ≤8、CFG ≤2.0"
    return out


FLUX3_KLEIN_DEFAULT_STEPS = 16  # verified_real_device（2026-12-31 真机 8/16/24 步对照）：默认 16 步，8 步快速档


def default_steps_for_family(template: dict, family: str | None = None) -> int:
    """按 Klein 家族给推荐默认步数：flux3 → 16（真机定版），flux2/其他 → 模板原值（4）。"""
    if str(family or "").lower() == "flux3":
        return int(template.get("flux3_default_steps", FLUX3_KLEIN_DEFAULT_STEPS))
    return int(template["steps"])


def template_model_family(template: dict, config) -> str | None:
    """按当前配置里的模型文件名判定模板的 Klein 家族（flux3 / flux2）；非 Klein 模板返回 None。"""
    if template.get("engine") != "flux2_klein":
        return None
    from .workflows import detect_flux_clip_type

    files = {r["role"]: r["filename"] for r in required_model_files(template, config)}
    return detect_flux_clip_type(files.get("unet", ""), files.get("clip", ""))


def effective_params(template: dict, preferred: dict | None = None, overrides: dict | None = None, *, family: str | None = None) -> dict:
    """模板默认 → 用户偏好记忆 → 本次手动覆盖 的优先级合并。

    family="flux3" 时模板默认步数取 flux3_default_steps（16），用户偏好/本次手动覆盖仍然优先。
    """
    params: dict[str, Any] = {
        "template_id": template["id"],
        "engine": template["engine"],
        "steps": default_steps_for_family(template, family),
        "cfg": template["cfg"],
        "sampler": template["sampler"],
        "scheduler": template["scheduler"],
        "negative": template.get("negative", ""),
        "quality_tags": template.get("quality_tags", ""),
        "aspect": template.get("default_aspect", "1:1"),
        "low_vram": False,
        "tiled_vae": False,
        "batch_size": 1,
    }
    for k, v in (preferred or {}).items():
        if k in ("steps", "cfg", "sampler", "scheduler", "aspect", "negative", "quality_tags", "low_vram", "tiled_vae", "lora", "width", "height", "auto_upscale"):
            params[k] = v
    for k, v in (overrides or {}).items():
        if v is not None and v != "":
            params[k] = v
    if "width" not in params or "height" not in params:
        w, h = get_aspect(template, params.get("aspect", template.get("default_aspect", "1:1")))
        params.setdefault("width", w)
        params.setdefault("height", h)
    # 分布为字符串"1024x1024"时解析
    if isinstance(params.get("width"), str) and "x" in params["width"]:
        w, h = params["width"].lower().split("x")[:2]
        params["width"], params["height"] = int(w), int(h)
    params["steps"] = int(params["steps"])
    params["cfg"] = float(params["cfg"])
    params["width"] = int(params["width"])
    params["height"] = int(params["height"])
    return params


def required_model_files(template: dict, config) -> list[dict]:
    """列出模板需要的模型文件（用 config 里的 model_files 覆盖默认文件名）。"""
    key = template["model_key"]
    facts = MODEL_FACTS.get(key, {})
    overrides = config.get("comfyui.model_files", {}) if config is not None else {}
    out: list[dict] = []
    if facts.get("engine") == "flux2_klein":
        mapping = {
            "unet": ("flux_klein_unet", facts["files"]["unet"]),
            "clip": ("flux_klein_clip", facts["files"]["clip"]),
            "vae": ("flux_klein_vae", facts["files"]["vae"]),
        }
        for role, (ov_key, default_name) in mapping.items():
            name = overrides.get(ov_key) or default_name
            out.append(
                {
                    "role": role,
                    "filename": name,
                    "folder": facts["folders"][role],
                    "label": facts["label"],
                    "source": facts["source"],
                    "license": facts["license"],
                    "size": facts["size"],
                    "vram_8gb": facts["vram_8gb"],
                    "vram_8gb_level": facts["vram_8gb_level"],
                }
            )
    elif facts.get("engine") == "sdxl":
        name = overrides.get("sdxl_checkpoint") or facts["files"]["checkpoint"]
        out.append(
            {
                "role": "checkpoint",
                "filename": name,
                "folder": "checkpoints",
                "label": facts["label"],
                "source": facts["source"],
                "license": facts["license"],
                "size": facts["size"],
                "vram_8gb": facts["vram_8gb"],
                "vram_8gb_level": facts["vram_8gb_level"],
            }
        )
    return out
