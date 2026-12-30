"""v4.3.0 新模型链路预设（骨架版）——所有未真机跑通的数值一律标「待本机实测」。

诚实口径（与「跑」群 #55 对齐，2026-12-30）：
- Qwen-Image-Edit-2511：节点链/参数按 docs.comfy.org（2026-12-24）与 comfy.org 模板核实，
  **尚未在宝宝电脑（RTX 5070 8GB）的 ComfyUI 跑通**，节点名与步数等神里绫华真机确认。
- SeedVR2 3B：ComfyUI v0.28+ 原生节点（官方模板核实），主模/VAE 字节校验与真机实测未回。
- RIFE v4.26：单文件 rife4.26.pkl + SHA-256 作为校验参考常量，待真机字节校验与实测。
- Qwen3-TTS 1.7B-CustomVoice：Windows 8GB 固定 bfloat16 + sdpa（免编译 flash-attn），
  只有 1.7B 支持 instruct 情绪指令（0.6B 会忽略）；原生 24kHz 单声道，混音统一升到 48kHz + loudnorm -16 LUFS。
- 以下默认值仍是**占位**（unverified_preset / 待本机实测），绝不写成实测结论：
  flux3 默认步数、FastH3-Omni 8 vs 16 步、BUNNY/Combat LoRA 权重。
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

SCHEMA = "lowvram-v43-presets/4.3"
UNVERIFIED_PRESET = "unverified_preset"
PENDING_REAL_DEVICE_TEST = "pending_real_device_test"

LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
MIX_SAMPLE_RATE = 48000
TTS_NATIVE_SAMPLE_RATE = 24000

# ============================================================
# 1) Qwen-Image-Edit-2511（改图）
# ============================================================
QWEN_EDIT_2511_DEFAULT_STEPS = 28  # 保守取值（官方原版 20–40 步区间内），待真机实测
QWEN_EDIT_2511_DEFAULT_CFG = 3.5  # 官方原版 CFG 3~4
QWEN_EDIT_2511_SHIFT = 3.1
QWEN_EDIT_2511_CFGNORM_STRENGTH = 1.0
QWEN_EDIT_2511_REFERENCE_METHOD = "index_timestep_zero"

QWEN_IMAGE_EDIT_2511: dict[str, Any] = {
    "id": "qwen_image_edit_2511",
    "name": "Qwen-Image-Edit-2511（GGUF Q4_K_M 改图，Apache-2.0）",
    "license": "Apache-2.0",
    "status": PENDING_REAL_DEVICE_TEST,
    "unverified_note": "节点链按 2026-12-24 官方文档与 comfy.org 模板核实；尚未在真机 ComfyUI 跑通，节点名与步数等神里绫华实测后确认。",
    "docs": "https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511",
    "files": [
        {
            "role": "unet",
            "filename": "qwen-image-edit-2511-Q4_K_M.gguf",
            "size_gb": 12.84,
            "folder": "ComfyUI/models/unet/",
            "loader": "Unet Loader (GGUF) / UnetLoaderGGUF",
        },
        {
            "role": "clip",
            "filename": "qwen_2.5_vl_7b_fp8_scaled.safetensors",
            "size_gb": 9.38,
            "folder": "ComfyUI/models/text_encoders/",
            "alternatives": [
                {"filename": "qwen_2.5_vl_7b_nvfp4.safetensors", "size_gb": 6.11, "note": "nvfp4 省显存备选"}
            ],
        },
        {
            "role": "vae",
            "filename": "qwen_image_vae.safetensors",
            "size_gb": 0.25,
            "folder": "ComfyUI/models/vae/",
        },
    ],
    "node_chain": [
        "UnetLoaderGGUF (Unet Loader (GGUF))",
        "ModelSamplingAuraFlow (shift=3.1)",
        "CFGNorm (strength=1)",
        "CLIPLoader (type=\"qwen_image\")",
        "VAELoader (qwen_image_vae)",
        "LoadImage + ImageScaleToTotalPixels (lanczos, 1MP)",
        "TextEncodeQwenImageEditPlus 正/负（最多 image1/image2/image3）",
        "FluxKontextMultiReferenceLatentMethod (index_timestep_zero) ×2",
        "VAEEncode",
        "KSampler (euler + simple)",
        "VAEDecode",
        "SaveImage",
    ],
    "params": {
        "shift": QWEN_EDIT_2511_SHIFT,
        "sampling": "flow",
        "cfgnorm_strength": QWEN_EDIT_2511_CFGNORM_STRENGTH,
        "cfgnorm_pre_cfg": False,
        "clip_type": "qwen_image",
        "scale_method": "lanczos",
        "megapixels": 1.0,
        "reference_latents_method": QWEN_EDIT_2511_REFERENCE_METHOD,
        "max_reference_images": 3,
        "steps_default": QWEN_EDIT_2511_DEFAULT_STEPS,
        "steps_range": [20, 40],
        "steps_status": PENDING_REAL_DEVICE_TEST,
        "cfg_default": QWEN_EDIT_2511_DEFAULT_CFG,
        "cfg_range": [3.0, 4.0],
        "sampler": "euler",
        "scheduler": "simple",
    },
    "gotchas": [
        "正/负 TextEncodeQwenImageEditPlus 都必须经过 FluxKontextMultiReferenceLatentMethod(index_timestep_zero)，否则容易串角色/串图。",
        "原版（不装 4 步 Lightning LoRA）20–40 步、CFG 3~4、euler + simple；严禁误留 CFG 1 或 7 以上（7–8 必烧图过曝）。",
        "ImageScaleToTotalPixels 用 lanczos 缩到 1MP 控显存；参考图最多 3 张（image1/2/3）。",
    ],
}


def validate_qwen_edit_steps(steps: int | None) -> int:
    """Qwen-Image-Edit-2511 步数校验：原版 20–40 步；None 取保守默认 28。"""
    if steps is None or steps == "":
        return QWEN_EDIT_2511_DEFAULT_STEPS
    try:
        n = int(steps)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"步数必须是整数，收到：{steps}") from exc
    if n < 20 or n > 40:
        raise ValueError(f"Qwen-Image-Edit-2511 原版步数需在 20–40 之间（不装 4 步 LoRA），收到：{n}")
    return n


def validate_qwen_edit_cfg(cfg: float | None) -> float:
    """Qwen-Image-Edit-2511 CFG 校验：原版只允许 3.0–4.0（严禁 1 或 7+）。"""
    if cfg is None or cfg == "":
        return QWEN_EDIT_2511_DEFAULT_CFG
    try:
        v = float(cfg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CFG 必须是数字，收到：{cfg}") from exc
    if v < 3.0 or v > 4.0:
        raise ValueError(f"Qwen-Image-Edit-2511 原版 CFG 必须在 3.0–4.0 之间（严禁 CFG 1 或 7+），收到：{v}")
    return v


# ============================================================
# 2) SeedVR2 3B 原生放大（ComfyUI v0.28+）
# ============================================================
SEEDVR2_TILE_SIZE = 512
SEEDVR2_TILE_OVERLAP = 128
SEEDVR2_TEMPORAL_SIZE = 64
SEEDVR2_TEMPORAL_OVERLAP = 8
SEEDVR2_COLOR_CORRECTION_DEFAULT = "lab"
SEEDVR2_COLOR_CORRECTION_ALLOWED = ("lab", "wavelet")
SEEDVR2_COLOR_CORRECTION_FORBIDDEN = ("none",)

SEEDVR2_3B: dict[str, Any] = {
    "id": "seedvr2_3b",
    "name": "SeedVR2 3B 原生视频放大（ComfyUI v0.28+ 内置节点）",
    "license": "Apache-2.0",
    "status": PENDING_REAL_DEVICE_TEST,
    "unverified_note": "原生节点与官方模板参数已核实；SeedVR2 3B 主模/VAE 重下后的字节校验与真机实测尚未回，待神里绫华确认。",
    "docs": "https://docs.comfy.org/tutorials/utility/seedvr2",
    "files": [
        {
            "role": "unet",
            "filename": "seedvr2_3b_int8_convrot.safetensors",
            "size_gb": 3.46,
            "folder": "ComfyUI/models/diffusion_models/",
            "alternatives": [
                {"filename": "seedvr2_3b_nvfp4.safetensors", "size_gb": 2.00, "note": "NVFP4 省显存备选（RTX 5070 Blackwell）"}
            ],
        },
        {
            "role": "vae",
            "filename": "seedvr2_ema_vae_fp16.safetensors",
            "size_gb": 0.501,
            "folder": "ComfyUI/models/vae/",
        },
    ],
    "node_chain": [
        "LoadVideo → GetVideoComponents",
        "ResizeImageMaskNode (scale by multiplier=2, lanczos)",
        "SeedVR2Preprocess (Pre-Process SeedVR2 Input)",
        "VAEEncodeTiled (VAE Encode (Tiled), tile_size=512, overlap=128)",
        "SeedVR2TemporalChunk (Split SeedVR2 Latent, auto)",
        "SeedVR2Conditioning (Apply SeedVR2 Conditioning)",
        "KSampler (steps=1, cfg=1.0, euler, simple, denoise=1.0)",
        "VAEDecodeTiled (VAE Decode (Tiled), tile_size=512, overlap=128)",
        "SeedVR2TemporalMerge (Merge SeedVR2 Latents)",
        "SeedVR2PostProcessing (Post-Process SeedVR2 Output, color_correction_method=lab)",
        "CreateVideo → SaveVideo",
    ],
    "params": {
        "steps": 1,
        "cfg": 1.0,
        "sampler": "euler",
        "scheduler": "simple",
        "denoise": 1.0,
        "tile_size": SEEDVR2_TILE_SIZE,
        "overlap": SEEDVR2_TILE_OVERLAP,
        "temporal_size": SEEDVR2_TEMPORAL_SIZE,
        "temporal_overlap": SEEDVR2_TEMPORAL_OVERLAP,
        "chunking_mode_default": "auto",
        "frames_per_chunk_rule": "4n+1",
        "color_correction_method": SEEDVR2_COLOR_CORRECTION_DEFAULT,
        "color_correction_options": list(SEEDVR2_COLOR_CORRECTION_ALLOWED),
        "color_correction_forbidden": list(SEEDVR2_COLOR_CORRECTION_FORBIDDEN),
        "scale_multiplier_default": 2,
    },
    "gotchas": [
        "一步模型：KSampler 锁死 1 步 / CFG=1，别改步数。",
        "8GB 防 OOM：VAE Encode/Decode (Tiled) 固定 tile_size=512, overlap=128；长视频用 Split SeedVR2 Latent 的 auto。",
        "手动切段时 frames_per_chunk 必须满足 4n+1（1/5/9/13/17/21…），否则节点直接报错。",
        "Post-Process SeedVR2 Output 的 color_correction_method 官方模板默认 none（会偏色），本工作台强制默认 lab（可选 wavelet），不得为 none。",
    ],
}


def validate_frames_per_chunk(n: Any) -> int:
    """SeedVR2 手动切段帧数校验：必须是 4n+1（1, 5, 9, 13, 17, 21 …）。"""
    try:
        v = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"frames_per_chunk 必须是整数，收到：{n}") from exc
    if v < 1 or (v - 1) % 4 != 0:
        raise ValueError(f"frames_per_chunk 必须满足 4n+1（1/5/9/13/17/21…），收到：{v}")
    return v


def choose_color_correction_method(method: str | None) -> str:
    """SeedVR2 色彩校正：默认 lab，可选 wavelet；明确禁止 none（官方模板默认 none 会偏色）。"""
    raw = str(method or "").strip().lower()
    if raw == "":
        return SEEDVR2_COLOR_CORRECTION_DEFAULT
    if raw in SEEDVR2_COLOR_CORRECTION_FORBIDDEN:
        raise ValueError("SeedVR2 的 color_correction_method 不得为 none（会偏色）；请用 lab 或 wavelet")
    if raw not in SEEDVR2_COLOR_CORRECTION_ALLOWED:
        raise ValueError(f"SeedVR2 的 color_correction_method 只允许 lab / wavelet，收到：{method}")
    return raw


def seedvr2_chunk_inputs(mode: str = "auto", frames_per_chunk: Any = None) -> dict[str, Any]:
    """生成 Split SeedVR2 Latent 节点输入：auto 或 manual（manual 校验 4n+1）。"""
    m = str(mode or "auto").strip().lower()
    if m == "auto":
        return {"chunking_mode": "auto"}
    if m != "manual":
        raise ValueError(f"chunking_mode 只允许 auto / manual，收到：{mode}")
    n = validate_frames_per_chunk(frames_per_chunk)
    return {"chunking_mode": "manual", "chunking_mode.frames_per_chunk": n}


# ============================================================
# 3) RIFE v4.26 补帧
# ============================================================
RIFE_V4_26_SHA256 = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
RIFE_V4_26: dict[str, Any] = {
    "id": "rife_v4_26",
    "name": "RIFE v4.26 补帧（24→48 fps）",
    "file": "rife4.26.pkl",
    "size_mb": 24.6,
    "sha256": RIFE_V4_26_SHA256,
    "license": "以 WanGP 上游说明为准",
    "source": "WanGP 官方单文件 rife4.26.pkl",
    "status": PENDING_REAL_DEVICE_TEST,
    "unverified_note": "SHA-256 仅作校验参考常量；待真机字节校验与 24→48 实测。",
}


def verify_rife_file(path: str | Path) -> dict[str, Any]:
    """计算 rife4.26.pkl 实际 SHA-256 并与参考常量比对（只读，不改文件）。"""
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"文件不存在：{p}", "expected": RIFE_V4_26_SHA256, "actual": "", "match": False, "unverified": True}
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    match = actual == RIFE_V4_26_SHA256
    return {
        "ok": match,
        "path": str(p),
        "expected": RIFE_V4_26_SHA256,
        "actual": actual,
        "match": match,
        "size_bytes": p.stat().st_size,
        "note": "哈希匹配只代表文件字节一致；真机补帧效果仍待实测。",
        "unverified": True,
    }


# ============================================================
# 4) Qwen3-TTS 1.7B-CustomVoice / Kokoro v1.1-zh
# ============================================================
QWEN3_TTS_17B_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
QWEN3_TTS_17B_LOAD_PARAMS = {"dtype": "torch.bfloat16", "attn_implementation": "sdpa"}

QWEN3_TTS_CHINESE_VOICES: list[dict[str, str]] = [
    {"id": "Vivian", "label": "Vivian · 明亮微叛逆年轻女声（中文）"},
    {"id": "Serena", "label": "Serena · 温柔年轻女声（中文）"},
    {"id": "Uncle_Fu", "label": "Uncle_Fu · 低沉醇厚男声（中文）"},
    {"id": "Dylan", "label": "Dylan · 北京口音青年男声（中文）"},
    {"id": "Eric", "label": "Eric · 成都口音男声（中文）"},
]

QWEN3_TTS_17B_CUSTOMVOICE: dict[str, Any] = {
    "id": "qwen3_tts_1_7b_customvoice",
    "name": "Qwen3-TTS 1.7B-CustomVoice（中文配音主力，Apache-2.0）",
    "model": QWEN3_TTS_17B_MODEL,
    "license": "Apache-2.0",
    "status": PENDING_REAL_DEVICE_TEST,
    "unverified_note": "加载参数与 5 位中文音色按官方/社区核实；真机权重推理与串行切换时序待本机实测。",
    "load_params": dict(QWEN3_TTS_17B_LOAD_PARAMS),
    "voices": [dict(v) for v in QWEN3_TTS_CHINESE_VOICES],
    "instruct_supported": True,
    "instruct_note": "只有 1.7B 支持 instruct 情绪/语气指令；0.6B 会忽略 instruct。",
    "native_audio": {"sample_rate": TTS_NATIVE_SAMPLE_RATE, "channels": 1},
    "mix": {"sample_rate": MIX_SAMPLE_RATE, "loudnorm": LOUDNORM_FILTER},
    "serial": "必须通过现有 GpuMutex（task=audio）与生图/生视频严格串行，杜绝 8GB OOM。",
    "size_note": "1.7B-CustomVoice 权重约 3.83GB + tokenizer 约 0.68GB ≈ 4.52GB。",
}

KOKORO_V1_1_ZH: dict[str, Any] = {
    "id": "kokoro_v1_1_zh",
    "name": "Kokoro-82M v1.1-zh（CPU 批量草稿，Apache-2.0）",
    "repo": "hexgrad/Kokoro-82M-v1.1-zh",
    "license": "Apache-2.0",
    "kind": "cpu",
    "size_note": "约 327MB；纯 CPU 不占显存（与生图/生视频不抢显存，但配音任务仍走 audio 互斥标记）。",
    "native_audio": {"sample_rate": TTS_NATIVE_SAMPLE_RATE, "channels": 1},
    "mix": {"sample_rate": MIX_SAMPLE_RATE, "loudnorm": LOUDNORM_FILTER},
    "status": PENDING_REAL_DEVICE_TEST,
}


def instruct_supported_by(model: str) -> bool:
    """只有 Qwen3-TTS 1.7B 支持 instruct 情绪指令；0.6B 会忽略。"""
    low = str(model or "").lower()
    return "1.7b" in low


# ============================================================
# 5) 待真机填报的占位预设（绝不写假数据）
# ============================================================
PENDING_PRESETS: list[dict[str, Any]] = [
    {
        "key": "flux3_default_steps",
        "scope": "templates",
        "label": "FLUX.3 Klein（flux3）默认步数",
        "current_placeholder": 16,
        "candidates": [8, 16],
        "status": UNVERIFIED_PRESET,
        "note": "占位值，待本机实测：flux3 步数（8 vs 16）对照数据未出；未写死为实测结论。",
    },
    {
        "key": "fasth3_omni_steps",
        "scope": "oneclick.camera",
        "label": "FastH3-Omni 默认步数（8 vs 16 步）",
        "current_placeholder": 8,
        "candidates": [8, 16],
        "status": UNVERIFIED_PRESET,
        "note": "占位值，待本机实测：8 vs 16 步成组对照数据未出。",
    },
    {
        "key": "bunny_lora_strength",
        "scope": "lora",
        "label": "BUNNY 2D Anime LoRA 默认权重（0 vs 0.6）",
        "current_placeholder": None,
        "candidates": [0.0, 0.6],
        "status": UNVERIFIED_PRESET,
        "note": "占位留空；0 vs 0.6 对照数据未出，待本机实测。",
    },
    {
        "key": "combat_lora_strength",
        "scope": "lora",
        "label": "Combat 打斗 LoRA 默认权重（0 vs 0.6）",
        "current_placeholder": None,
        "candidates": [0.0, 0.6],
        "status": UNVERIFIED_PRESET,
        "note": "占位留空；0 vs 0.6 对照数据未出，待本机实测。",
    },
]


def overview() -> dict[str, Any]:
    """给 GET /api/v2/v43/presets 的只读总览。"""
    return copy.deepcopy(
        {
            "schema": SCHEMA,
            "qwen_image_edit_2511": QWEN_IMAGE_EDIT_2511,
            "seedvr2_3b": SEEDVR2_3B,
            "rife_v4_26": RIFE_V4_26,
            "qwen3_tts_1_7b_customvoice": QWEN3_TTS_17B_CUSTOMVOICE,
            "kokoro_v1_1_zh": KOKORO_V1_1_ZH,
            "pending_presets": PENDING_PRESETS,
            "unverified": True,
        }
    )
