"""v4.3.0 新模型链路预设 —— 已回填 RTX 5070 Laptop 8GB 真机实测（2026-12-30 #105；2026-12-31 #209/#226/#229/#241）。

诚实口径（`seed=42`, `832×480`, 5s，同帧同种子）：
- 已定稿（`verified_real_device`）：
  - （2026-12-30 #105）FastH3-Omni pruned 步数**写死 8**：16 步实测 denoising 仍为 8/8，中间帧与 8 步逐字节相同
    （固定 8 步蒸馏，步数参数被忽略）→ UI/后端都不再暴露无效的假步数选项；
  - （2026-12-30 #105）BUNNY Pure 2D Anime 默认权重 0.6（237.1s vs 0 权重 261.5s，更干净平涂、线条更稳）；
  - （2026-12-30 #105）Combat 默认权重 0.6（340.0s vs 0 权重 422.1s，动作接触更实、更动态）；
  - （2026-12-30 #105）WanGP LoRA 必须放 `loras/minimax_h3/` 子目录，settings 字段名是 `activated_loras`（不是 `loras`）；
  - （2026-12-30 #105）下载校验：RIFE v4.26 24,636,301 bytes + SHA-256 完全一致；SeedVR2 3B 去掉 `split_files/`
    前缀后下载成功，主模 3,458,259,704 bytes（SHA-256 前缀 c3dec8bc…a157）、VAE 501,324,814 bytes
    （SHA-256 前缀 20678548…2ca1，完整哈希待补核）；
  - （2026-12-30 #105）缓存路径强制纯英文：TRITON_CACHE_DIR 指向中文路径时，SSH 会话编码会把 WanGP 弄挂；
    `E:\\muse\\triton-cache` 实测正常 → 工作台统一兜底到 `E:\\lowvram-studio\\cache\\triton`；
  - （2026-12-31 #226）**Qwen-Image-Edit-2511 转正**：此前 VAEDecode 崩溃根因是 D 盘 16GB pagefile 未生效
    （注册表 `PagefileOnOsVolume=1`）；改为 `0` 重启生效后（总虚拟内存 48.4GB），1024×1024 / 20 步 / CFG 4 /
    euler+simple / shift 3.1 / CFGNorm 1 / seed 42 / lowvram 正常 **GPU VAE decode** 跑通无崩溃，
    `Prompt executed in 313.74s`（约 5 分钟）、`status: success`、显存峰值约 7.6GB，
    输出 `E:\\成品\\qwen_edit_pagefile_test_00001_.png`（1,551,334 B，雪山黄昏背景替换且保持人物主体）；
    ⚠️ 单张约 5 分钟、显存峰值约 7.6GB，运行时避免同开 WanGP / 游戏；
  - （2026-12-31 #209）**Kokoro v1.1-zh 转正**：`E:\\muse\\kokoro-venv`（Python 3.11）已装 kokoro 0.9.4 +
    misaki[zh] + 真 jieba 0.42.1（19,214,172 B，SHA-256 与 PyPI 一致）及模型 312.1MB；中文样音
    `E:\\成品\\kokoro_sample_20261231.wav`（音色 zf_001，4.9s，235,244 B，CUDA 总耗时 29.5s）；
  - （2026-12-31 #229）**flux3 步数定版**：`build_flux2_txt2img`（flux3-image-klein-int8-convrot + qwen3vl_4b_int8
    CLIP type=flux3 + flux2-vae，1024×1024，seed 42）8/16/24 步各 2 轮：稳态 4.2s / 8.1s / 12.1s
    （约 0.5s/步线性），同参数双轮 sha256 严格一致、三组哈希互不相同 → 步数真生效；8 步已干净完整，
    16 步花瓣/水面细节略收敛，24 步无可见增益（8–16 步饱和）→ 默认保持 16 步，8 步作快速档，不推荐 24 步作默认。
  - （2026-12-31 #241）**SeedVR2 3B 放大转正**：ComfyUI 原生节点（SeedVR2Preprocess / Conditioning / PostProcessing +
    VAEEncodeTiled/DecodeTiled tile_size=512 / overlap=128 + KSampler 1 步 / cfg=1 / euler+simple / denoise=1 / seed=42），
    模型 `seedvr2_3b_int8_convrot` + `seedvr2_ema_vae_fp16`，`--lowvram`；输入 `test_combat_w06.mp4` 第 50 帧 832×480
    （`lanczos` 预放大 x2）→ 输出 1664×960（`E:\\成品\\seedvr2_test_2x.png`，2,280,908 B）；冷跑（含模型加载）12.1s、
    稳态 3.1s/帧（107 帧约 5.5 分钟）、显存峰值 5876 MiB；比 `lanczos x2` 明显锐利（头发/衣纹/边缘细节回来，背景呈
    绘画笔触），有轻微红边过锐伪影（如实标注）；运行时别与 WanGP / 游戏同跑。
  - （2026-12-31 #241）**RIFE v4.26 补帧转正**：新装 `ComfyUI-Frame-Interpolation` 到 `custom_nodes`（精简
    `__init__.py` 只导入 RIFE，原备份 `__init__.py.orig`，未新装 pip 包）；`rife4.26.pkl`（sha256 45c7f741…）转
    `ckpts/rife/rife426.pth`（去 `module.` 前缀 + 去 `teacher`/`caltime` 训练键，198→158 键，原文件未动）；
    输入 `test_combat_w06.mp4` 832×480 24fps 107 帧，multiplier=2 / fast_mode / ensemble / scale=1.0 / float32 →
    输出 48fps 213 帧 832×480（`E:\\成品\\rife_test_48fps.mp4`，2,183,351 B），耗时 12.2s、显存峰值 2036 MiB；
    抽插帧对比手臂位置居中、无明显拖影/变形。
- 仍未完成（诚实保留 `pending_real_device_test`）：
  - Qwen3-TTS 1.7B-CustomVoice：真机权重推理与串行切换时序仍待本机实测（#238 口径：Kokoro v1.1-zh 已是正式中文配音
    路线，不阻塞 v4.3.0，Release 说明里如实写清未实测）。
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

from .wangp_client import FASTH3_OMNI_FIXED_STEPS, is_fasth3_omni_model  # noqa: F401  (re-export)

SCHEMA = "lowvram-v43-presets/4.3"
UNVERIFIED_PRESET = "unverified_preset"
PENDING_REAL_DEVICE_TEST = "pending_real_device_test"
VERIFIED_REAL_DEVICE = "verified_real_device"
REAL_DEVICE_DATE = "2026-12-30"
REAL_DEVICE_LABEL = "RTX 5070 Laptop 8GB（seed=42, 832×480, 5s, 同帧同种子）"
REAL_DEVICE_DATE_1231 = "2026-12-31"
REAL_DEVICE_LABEL_1231 = "RTX 5070 Laptop 8GB（2026-12-31 复测）"

LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"
MIX_SAMPLE_RATE = 48000
TTS_NATIVE_SAMPLE_RATE = 24000

# ============================================================
# 0) 2026-12-30 真机实测已定稿的默认参数（verified_real_device）
# ============================================================
FASTH3_OMNI_STEPS_NOTE = (
    "FastH3-Omni pruned 是固定 8 步蒸馏：真机 16 步实测 denoising 仍是 8/8，中间帧与 8 步逐字节相同"
    "（步数参数被忽略）。v4.3.0 起步数写死 8，界面与后端都不再提供无效的步数选项。"
)
FASTH3_OMNI_STEPS: dict[str, Any] = {
    "key": "fasth3_omni_steps",
    "scope": "oneclick.camera + storyboard + jobs.video",
    "label": "FastH3-Omni pruned 采样步数（锁定）",
    "value": FASTH3_OMNI_FIXED_STEPS,
    "locked": True,
    "candidates": [8, 16],
    "status": VERIFIED_REAL_DEVICE,
    "real_device": {
        "date": REAL_DEVICE_DATE,
        "device": REAL_DEVICE_LABEL,
        "finding": "16 步日志实测 denoising 仍为 8/8，中间帧与 8 步逐字节相同 → 固定 8 步蒸馏，步数参数被忽略",
    },
    "note": FASTH3_OMNI_STEPS_NOTE,
}

BUNNY_LORA_DEFAULT_WEIGHT = 0.6
COMBAT_LORA_DEFAULT_WEIGHT = 0.6
VIDEO_LORA_SUBDIR = "minimax_h3"

VIDEO_LORA_DEFAULTS: list[dict[str, Any]] = [
    {
        "id": "bunny_pure_2d_anime",
        "name": "BUNNY Pure 2D Anime",
        "match_tokens": ["bunny"],
        "default_weight": BUNNY_LORA_DEFAULT_WEIGHT,
        "status": VERIFIED_REAL_DEVICE,
        "real_device": {
            "date": REAL_DEVICE_DATE,
            "device": REAL_DEVICE_LABEL,
            "weight_0_seconds": 261.5,
            "weight_06_seconds": 237.1,
            "finding": "0.6 画面更干净平涂、线条更稳；0 也已经是动漫风 → 默认 0.6",
        },
        "folder": f"loras/{VIDEO_LORA_SUBDIR}/",
        "settings_field": "activated_loras",
    },
    {
        "id": "combat",
        "name": "Combat",
        "match_tokens": ["combat"],
        "default_weight": COMBAT_LORA_DEFAULT_WEIGHT,
        "status": VERIFIED_REAL_DEVICE,
        "real_device": {
            "date": REAL_DEVICE_DATE,
            "device": REAL_DEVICE_LABEL,
            "weight_0_seconds": 422.1,
            "weight_06_seconds": 340.0,
            "finding": "0.6 动作接触更实、更动态 → 默认 0.6",
        },
        "folder": f"loras/{VIDEO_LORA_SUBDIR}/",
        "settings_field": "activated_loras",
    },
]

# ---- 2026-12-31 #229：flux3 步数真机对照定版 ----
FLUX3_DEFAULT_STEPS = 16
FLUX3_QUICK_STEPS = 8
FLUX3_STEPS_REAL_DEVICE: dict[str, Any] = {
    "key": "flux3_default_steps",
    "scope": "templates",
    "label": "FLUX.3 Klein（flux3）默认步数（真机 8/16/24 步对照）",
    "value": FLUX3_DEFAULT_STEPS,
    "candidates": [8, 16, 24],
    "quick_steps": FLUX3_QUICK_STEPS,
    "recommended_max_steps": 16,
    "status": VERIFIED_REAL_DEVICE,
    "real_device": {
        "date": REAL_DEVICE_DATE_1231,
        "device": REAL_DEVICE_LABEL_1231,
        "method": (
            "build_flux2_txt2img：flux3-image-klein-int8-convrot + qwen3vl_4b_int8（CLIP type=flux3）+ flux2-vae，"
            "1024×1024，同 seed 42，8/16/24 步各跑 2 轮"
        ),
        "steady_seconds": {"8": 4.2, "16": 8.1, "24": 12.1},
        "seconds_per_step": 0.5,
        "deterministic": True,
        "steps_effective": True,
        "finding": (
            "稳态（模型已热）8 步 4.2s / 16 步 8.1s / 24 步 12.1s，约 0.5s/步线性；同参数双轮出图 sha256 严格一致"
            "（确定性），三组哈希互不相同 → 步数真生效（不同于 FastH3）；8 步构图已干净完整，16 步花瓣/水面细节略收敛，"
            "24 步无可见增益（8–16 步饱和）"
        ),
    },
    "note": "默认保持 16 步（约 8s，质量优先）；8 步作快速档（约 4s，真实生效）；不推荐 24 步作默认。",
}

VERIFIED_PRESETS: list[dict[str, Any]] = [
    copy.deepcopy(FASTH3_OMNI_STEPS),
    copy.deepcopy(FLUX3_STEPS_REAL_DEVICE),
    {
        "key": "bunny_lora_strength",
        "scope": "lora.video",
        "label": "BUNNY Pure 2D Anime LoRA 默认权重（0 vs 0.6 已对照）",
        "value": BUNNY_LORA_DEFAULT_WEIGHT,
        "candidates": [0.0, 0.6],
        "status": VERIFIED_REAL_DEVICE,
        "real_device": copy.deepcopy(VIDEO_LORA_DEFAULTS[0]["real_device"]),
        "note": "真机对照：0 权重 261.5s / 0.6 权重 237.1s；0.6 更干净平涂、线条更稳 → 默认 0.6（verified_real_device）。",
    },
    {
        "key": "combat_lora_strength",
        "scope": "lora.video",
        "label": "Combat 打斗 LoRA 默认权重（0 vs 0.6 已对照）",
        "value": COMBAT_LORA_DEFAULT_WEIGHT,
        "candidates": [0.0, 0.6],
        "status": VERIFIED_REAL_DEVICE,
        "real_device": copy.deepcopy(VIDEO_LORA_DEFAULTS[1]["real_device"]),
        "note": "真机对照：0 权重 422.1s / 0.6 权重 340.0s；0.6 动作接触更实、更动态 → 默认 0.6（verified_real_device）。",
    },
]


def find_video_lora_default(name: str) -> dict[str, Any] | None:
    """按 LoRA 文件名/名字匹配已实测的默认权重条目（BUNNY / Combat）。"""
    low = str(name or "").replace("\\", "/").lower()
    if not low:
        return None
    for entry in VIDEO_LORA_DEFAULTS:
        if any(tok in low for tok in entry["match_tokens"]):
            return copy.deepcopy(entry)
    return None


def default_video_lora_weight(name: str) -> float | None:
    """已定稿的视频 LoRA 默认权重（BUNNY Pure 2D Anime / Combat → 0.6）；其他返回 None。"""
    entry = find_video_lora_default(name)
    return float(entry["default_weight"]) if entry else None


# ============================================================
# 1) Qwen-Image-Edit-2511（改图）—— 2026-12-31 真机跑通（#226），已转正
# ============================================================
QWEN_EDIT_2511_DEFAULT_STEPS = 20  # 2026-12-31 真机实测 20 步跑通（官方原版 20–40 步区间下限）
QWEN_EDIT_2511_DEFAULT_CFG = 4.0  # 2026-12-31 真机实测 CFG 4 跑通（官方原版 CFG 3~4）
QWEN_EDIT_2511_SHIFT = 3.1
QWEN_EDIT_2511_CFGNORM_STRENGTH = 1.0
QWEN_EDIT_2511_REFERENCE_METHOD = "index_timestep_zero"
QWEN_EDIT_2511_RUNTIME_WARNING = (
    "⚠️ 单张约 5 分钟（313.74s）、显存峰值约 7.6GB：运行时避免同开 WanGP / 游戏。"
)
QWEN_EDIT_2511_PAGEFILE_ROOT_CAUSE = (
    "此前 VAEDecode 崩溃的根因：D 盘 16GB pagefile 未生效（注册表 PagefileOnOsVolume=1，SMSS 只考虑系统盘）；"
    "改为 0 重启生效后（总虚拟内存 48.4GB），正常 GPU VAE decode 跑通无崩溃。"
)

QWEN_IMAGE_EDIT_2511: dict[str, Any] = {
    "id": "qwen_image_edit_2511",
    "name": "Qwen-Image-Edit-2511（GGUF Q4_K_M 改图，Apache-2.0）",
    "license": "Apache-2.0",
    "status": VERIFIED_REAL_DEVICE,
    "runtime_warning": QWEN_EDIT_2511_RUNTIME_WARNING,
    "verified_note": (
        "2026-12-31 真机（RTX 5070 Laptop 8GB）跑通：1024×1024、20 步、CFG 4、euler/simple、shift=3.1、"
        "CFGNorm=1、seed 42、lowvram，正常 GPU VAE decode 无崩溃，Prompt executed in 313.74s（约 5 分钟），"
        "显存峰值约 7.6GB，输出 E:\\成品\\qwen_edit_pagefile_test_00001_.png（1,551,334 B，"
        "雪山黄昏背景替换且保持人物主体）。"
    ),
    "docs": "https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511",
    "real_device": {
        "date": REAL_DEVICE_DATE_1231,
        "device": REAL_DEVICE_LABEL_1231,
        "outcome": "success",
        "resolution": "1024x1024",
        "steps": QWEN_EDIT_2511_DEFAULT_STEPS,
        "cfg": QWEN_EDIT_2511_DEFAULT_CFG,
        "sampler": "euler",
        "scheduler": "simple",
        "shift": QWEN_EDIT_2511_SHIFT,
        "cfgnorm_strength": QWEN_EDIT_2511_CFGNORM_STRENGTH,
        "seed": 42,
        "low_vram": True,
        "vae_decode": "GPU",
        "prompt_executed_s": 313.74,
        "vram_peak_gb": 7.6,
        "total_virtual_memory_gb": 48.4,
        "output": "E:\\成品\\qwen_edit_pagefile_test_00001_.png",
        "output_bytes": 1551334,
        "root_cause": QWEN_EDIT_2511_PAGEFILE_ROOT_CAUSE,
        "summary": (
            "pagefile 生效后正常 GPU VAE decode 跑通：Prompt executed in 313.74s、status: success、"
            "显存峰值约 7.6GB；出图 1,551,334 B（雪山黄昏背景替换且保持人物主体）。"
        ),
    },
    "real_device_history": [
        {
            "date": REAL_DEVICE_DATE,
            "device": REAL_DEVICE_LABEL,
            "outcome": "disconnected",
            "vram_peak_gb": 7.4,
            "elapsed_s": 160,
            "summary": "2026-12-30 首测：显存冲到 7.4GB、约 160 秒时电脑断连（后查明是 pagefile 未生效导致内存顶崩），不算通过。",
        },
        {
            "date": REAL_DEVICE_DATE_1231,
            "device": REAL_DEVICE_LABEL_1231,
            "outcome": "vae_decode_crash",
            "vram_peak_gb": 7.6,
            "sampling_s": 284,
            "summary": (
                "2026-12-31 复测（pagefile 仍未生效）：ComfyUI --cpu-vae --lowvram，采样 20/20 跑完（4 分 44 秒、"
                "约 14.2s/步、显存峰值约 7.6GB）后在 VAEDecode 处 access violation、0 输出；CPU VAE 也没救回来，"
                "证明根因是 pagefile。"
            ),
        },
    ],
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
        "steps_status": VERIFIED_REAL_DEVICE,
        "verified_steps": 20,
        "cfg_default": QWEN_EDIT_2511_DEFAULT_CFG,
        "cfg_range": [3.0, 4.0],
        "verified_cfg": 4.0,
        "sampler": "euler",
        "scheduler": "simple",
        "recommended_low_vram": True,
        "verified_low_vram": True,
    },
    "gotchas": [
        "正/负 TextEncodeQwenImageEditPlus 都必须经过 FluxKontextMultiReferenceLatentMethod(index_timestep_zero)，否则容易串角色/串图。",
        "原版（不装 4 步 Lightning LoRA）20–40 步、CFG 3~4、euler + simple；严禁误留 CFG 1 或 7 以上（7–8 必烧图过曝）。",
        "ImageScaleToTotalPixels 用 lanczos 缩到 1MP 控显存；参考图最多 3 张（image1/2/3）。",
        "⚠️ 单张约 5 分钟（1024×1024 / 20 步实测 313.74s）、显存峰值约 7.6GB：运行时不要同开 WanGP / 游戏。",
        "此前 VAEDecode 崩溃（access violation）根因是 pagefile 未生效（PagefileOnOsVolume=1）：先确认虚拟内存真生效（提交上限明显大于物理内存）再跑，否则采样跑完也会在解码时崩。",
    ],
}


def validate_qwen_edit_steps(steps: int | None) -> int:
    """Qwen-Image-Edit-2511 步数校验：原版 20–40 步；None 取真机实测默认 20 步。"""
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
    """Qwen-Image-Edit-2511 CFG 校验：原版只允许 3.0–4.0（严禁 1 或 7+）；None 取真机实测默认 4.0。"""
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
# 2) SeedVR2 3B 原生放大（ComfyUI v0.28+）—— 2026-12-31 真机转正（完整哈希待补核）
# ============================================================
SEEDVR2_TILE_SIZE = 512
SEEDVR2_TILE_OVERLAP = 128
SEEDVR2_TEMPORAL_SIZE = 64
SEEDVR2_TEMPORAL_OVERLAP = 8
SEEDVR2_COLOR_CORRECTION_DEFAULT = "lab"
SEEDVR2_COLOR_CORRECTION_ALLOWED = ("lab", "wavelet")
SEEDVR2_COLOR_CORRECTION_FORBIDDEN = ("none",)

# 2026-12-30 真机实测：带 split_files/ 前缀的旧路径 404；正确路径不带 split_files/ 前缀。
SEEDVR2_REPO_ID = "Comfy-Org/SeedVR2"
SEEDVR2_UNET_SIZE_BYTES = 3_458_259_704
SEEDVR2_VAE_SIZE_BYTES = 501_324_814
SEEDVR2_UNET_SHA256_PREFIX = "c3dec8bc"
SEEDVR2_UNET_SHA256_SUFFIX = "a157"
SEEDVR2_VAE_SHA256_PREFIX = "20678548"
SEEDVR2_VAE_SHA256_SUFFIX = "2ca1"
SEEDVR2_UNET_DOWNLOAD_PATH = f"{SEEDVR2_REPO_ID}/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors"
SEEDVR2_VAE_DOWNLOAD_PATH = f"{SEEDVR2_REPO_ID}/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors"

SEEDVR2_RUNTIME_WARNING = (
    "⚠️ 稳态约 3.1s/帧（107 帧约 5.5 分钟）、显存峰值 5876 MiB：运行时避免同开 WanGP / 游戏；有轻微红边过锐伪影。"
)

SEEDVR2_3B: dict[str, Any] = {
    "id": "seedvr2_3b",
    "name": "SeedVR2 3B 原生视频放大（ComfyUI v0.28+ 内置节点）",
    "license": "Apache-2.0",
    "status": VERIFIED_REAL_DEVICE,
    "download_status": VERIFIED_REAL_DEVICE,
    "runtime_warning": SEEDVR2_RUNTIME_WARNING,
    "verified_note": (
        "2026-12-31 真机（RTX 5070 Laptop 8GB，--lowvram）跑通：ComfyUI 原生节点 SeedVR2Preprocess / Conditioning / "
        "PostProcessing + VAEEncodeTiled/DecodeTiled（tile_size=512 / overlap=128）+ KSampler（1 步 / cfg=1 / euler+simple / "
        "denoise=1 / seed=42），模型 seedvr2_3b_int8_convrot + seedvr2_ema_vae_fp16；输入 test_combat_w06.mp4 第 50 帧 "
        "832×480（lanczos 预放大 x2）→ 输出 1664×960（E:\\成品\\seedvr2_test_2x.png，2,280,908 B）；"
        "冷跑（含模型加载）12.1s、稳态 3.1s/帧（107 帧约 5.5 分钟）、显存峰值 5876 MiB；"
        "比 lanczos x2 明显锐利（头发/衣纹/边缘细节回来，背景呈绘画笔触），有轻微红边过锐伪影。"
    ),
    "real_device": {
        "date": REAL_DEVICE_DATE_1231,
        "device": "RTX 5070 Laptop 8GB（--lowvram）",
        "outcome": "success",
        "input": "test_combat_w06.mp4 第 50 帧 832×480（lanczos 预放大 x2）",
        "resolution_in": "832x480",
        "resolution_out": "1664x960",
        "scale_multiplier": 2,
        "sampler": "euler",
        "scheduler": "simple",
        "steps": 1,
        "cfg": 1.0,
        "denoise": 1.0,
        "seed": 42,
        "low_vram": True,
        "models": ["seedvr2_3b_int8_convrot", "seedvr2_ema_vae_fp16"],
        "cold_run_s": 12.1,
        "steady_s_per_frame": 3.1,
        "frames_est": 107,
        "est_107_frames_min": 5.5,
        "vram_peak_mib": 5876,
        "output": "E:\\成品\\seedvr2_test_2x.png",
        "output_bytes": 2280908,
        "finding": (
            "比 lanczos x2 明显锐利：头发/衣纹/边缘细节回来，背景呈绘画笔触；有轻微红边过锐伪影（如实标注）；"
            "稳态 3.1s/帧 → 107 帧约 5.5 分钟，显存峰值 5876 MiB，运行时避免同开 WanGP / 游戏。"
        ),
    },
    "docs": "https://docs.comfy.org/tutorials/utility/seedvr2",
    "download_path_fix": {
        "date": REAL_DEVICE_DATE,
        "finding": "带 split_files/ 前缀的旧路径实测 404；正确路径无 split_files/ 前缀（Comfy-Org/SeedVR2/resolve/main/<folder>/<file>）",
        "download_note": "真机单连接约 90KB/s，改 16 线程分片后约 30MB/s，130 秒下完。",
    },
    "files": [
        {
            "role": "unet",
            "filename": "seedvr2_3b_int8_convrot.safetensors",
            "size_gb": 3.46,
            "size_bytes": SEEDVR2_UNET_SIZE_BYTES,
            "folder": "ComfyUI/models/diffusion_models/",
            "download_path": SEEDVR2_UNET_DOWNLOAD_PATH,
            "download_url": f"{{hf}}/{SEEDVR2_UNET_DOWNLOAD_PATH}",
            "sha256_prefix": SEEDVR2_UNET_SHA256_PREFIX,
            "sha256_suffix": SEEDVR2_UNET_SHA256_SUFFIX,
            "sha256_display": f"{SEEDVR2_UNET_SHA256_PREFIX}…{SEEDVR2_UNET_SHA256_SUFFIX}",
            "hash_status": "prefix_only_full_pending",
            "hash_note": "2026-12-30 真机实测：字节数 3,458,259,704 精确一致；SHA-256 前缀 c3dec8bc…a157 已核，完整哈希待补核。",
            "alternatives": [
                {"filename": "seedvr2_3b_nvfp4.safetensors", "size_gb": 2.00, "note": "NVFP4 省显存备选（RTX 5070 Blackwell）"}
            ],
        },
        {
            "role": "vae",
            "filename": "seedvr2_ema_vae_fp16.safetensors",
            "size_gb": 0.501,
            "size_bytes": SEEDVR2_VAE_SIZE_BYTES,
            "folder": "ComfyUI/models/vae/",
            "download_path": SEEDVR2_VAE_DOWNLOAD_PATH,
            "download_url": f"{{hf}}/{SEEDVR2_VAE_DOWNLOAD_PATH}",
            "sha256_prefix": SEEDVR2_VAE_SHA256_PREFIX,
            "sha256_suffix": SEEDVR2_VAE_SHA256_SUFFIX,
            "sha256_display": f"{SEEDVR2_VAE_SHA256_PREFIX}…{SEEDVR2_VAE_SHA256_SUFFIX}",
            "hash_status": "prefix_only_full_pending",
            "hash_note": "2026-12-30 真机实测：字节数 501,324,814 精确一致；SHA-256 前缀 20678548…2ca1 已核，完整哈希待补核。",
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
        "verified_low_vram": True,
    },
    "gotchas": [
        "一步模型：KSampler 锁死 1 步 / CFG=1，别改步数。",
        "8GB 防 OOM：VAE Encode/Decode (Tiled) 固定 tile_size=512, overlap=128；长视频用 Split SeedVR2 Latent 的 auto。",
        "手动切段时 frames_per_chunk 必须满足 4n+1（1/5/9/13/17/21…），否则节点直接报错。",
        "Post-Process SeedVR2 Output 的 color_correction_method 官方模板默认 none（会偏色），本工作台强制默认 lab（可选 wavelet），不得为 none。",
        "下载路径不要带 split_files/ 前缀（真机实测 404）；正确路径：Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors 与 .../vae/seedvr2_ema_vae_fp16.safetensors。",
        "⚠️ 真机口径（2026-12-31 #241）：--lowvram，KSampler 1 步 / cfg=1 / euler+simple / denoise=1 / seed=42；稳态约 3.1s/帧（107 帧约 5.5 分钟）、显存峰值 5876 MiB，运行时避免同开 WanGP / 游戏。",
        "真机观感：比 lanczos x2 明显锐利，头发/衣纹/边缘细节回来，背景呈绘画笔触；有轻微红边过锐伪影（如实标注，不夸大）。",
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
# 3) RIFE v4.26 补帧 —— 2026-12-31 真机转正（下载字节 & SHA-256 完整核验）
# ============================================================
RIFE_V4_26_SHA256 = "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
RIFE_V4_26_SIZE_BYTES = 24_636_301
RIFE_V4_26_DOWNLOAD_PATH = "DeepBeepMeep/Wan2.1/resolve/main/rife4.26.pkl"
RIFE_V4_26: dict[str, Any] = {
    "id": "rife_v4_26",
    "name": "RIFE v4.26 补帧（24→48 fps）",
    "file": "rife4.26.pkl",
    "size_mb": 24.6,
    "size_bytes": RIFE_V4_26_SIZE_BYTES,
    "sha256": RIFE_V4_26_SHA256,
    "download_path": RIFE_V4_26_DOWNLOAD_PATH,
    "download_url": f"{{hf}}/{RIFE_V4_26_DOWNLOAD_PATH}",
    "download_status": VERIFIED_REAL_DEVICE,
    "checksum_verified_real_device": True,
    "checksum_note": "2026-12-30 真机（E:\\muse\\downloads\\rife4.26.pkl）：24,636,301 bytes，SHA-256 45c7f741…f53f 与常量完全一致。",
    "license": "MIT（WanGP 官方单文件）",
    "source": "WanGP 官方单文件 rife4.26.pkl",
    "status": VERIFIED_REAL_DEVICE,
    "deploy": {
        "date": REAL_DEVICE_DATE_1231,
        "node_pack": "ComfyUI-Frame-Interpolation",
        "node_pack_dir": "ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation",
        "node_pack_note": (
            "2026-12-31 新装到 custom_nodes：精简 __init__.py 只导入 RIFE（原文件备份为 __init__.py.orig），未新装任何 pip 包。"
        ),
        "checkpoint": "ckpts/rife/rife426.pth",
        "checkpoint_note": (
            "由 rife4.26.pkl（sha256 45c7f741…f53f）转换：去 module. 前缀 + 去 teacher/caltime 训练键，198→158 键；原文件未动。"
        ),
    },
    "real_device": {
        "date": REAL_DEVICE_DATE_1231,
        "device": "RTX 5070 Laptop 8GB",
        "outcome": "success",
        "input": "test_combat_w06.mp4 832×480 24fps 107 帧",
        "params": {"multiplier": 2, "fast_mode": True, "ensemble": True, "scale": 1.0, "dtype": "float32"},
        "output_fps": 48,
        "output_frames": 213,
        "output_resolution": "832x480",
        "output": "E:\\成品\\rife_test_48fps.mp4",
        "output_bytes": 2183351,
        "elapsed_s": 12.2,
        "vram_peak_mib": 2036,
        "finding": "抽插帧对比手臂位置居中，无明显拖影/变形。",
    },
    "verified_note": (
        "2026-12-31 真机（RTX 5070 Laptop 8GB）补帧跑通：输入 test_combat_w06.mp4 832×480 24fps 107 帧，"
        "multiplier=2 / fast_mode / ensemble / scale=1.0 / float32 → 48fps 213 帧 832×480"
        "（E:\\成品\\rife_test_48fps.mp4，2,183,351 B），耗时 12.2s、显存峰值 2036 MiB；"
        "抽插帧对比手臂位置居中、无明显拖影/变形。部署：新装 ComfyUI-Frame-Interpolation（精简 __init__.py 只导入 RIFE，"
        "原备份 __init__.py.orig，未新装 pip 包）；rife4.26.pkl 转 ckpts/rife/rife426.pth（去 module. 前缀 + 去 teacher/caltime "
        "训练键，198→158 键，原文件未动）。"
    ),
}


def verify_rife_file(path: str | Path) -> dict[str, Any]:
    """计算 rife4.26.pkl 实际 SHA-256 / 字节数并与真机核验常量比对（只读，不改文件）。"""
    p = Path(path)
    if not p.is_file():
        return {
            "ok": False,
            "error": f"文件不存在：{p}",
            "expected": RIFE_V4_26_SHA256,
            "expected_size_bytes": RIFE_V4_26_SIZE_BYTES,
            "actual": "",
            "match": False,
            "size_match": False,
            "unverified": True,
        }
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    size = p.stat().st_size
    match = actual == RIFE_V4_26_SHA256
    size_match = size == RIFE_V4_26_SIZE_BYTES
    return {
        "ok": match and size_match,
        "path": str(p),
        "expected": RIFE_V4_26_SHA256,
        "actual": actual,
        "match": match,
        "expected_size_bytes": RIFE_V4_26_SIZE_BYTES,
        "size_bytes": size,
        "size_match": size_match,
        "note": "哈希/字节数匹配只代表文件与真机核验过的 rife4.26.pkl 一致；补帧需按 deploy 转成 ckpts/rife/rife426.pth 给 ComfyUI-Frame-Interpolation 用（2026-12-31 真机已补帧通过）。",
        "unverified": True,
    }


def verify_seedvr2_file(path: str | Path, role: str = "unet") -> dict[str, Any]:
    """核对 SeedVR2 3B 主模/VAE 的精确字节数与 SHA-256 前缀/后缀（完整哈希待补核）。

    2026-12-30 真机回传的只有前缀 + 后缀，所以这里作前缀校验；完整 hash 仍标 prefix_only_full_pending。
    """
    files = {f["role"]: f for f in SEEDVR2_3B["files"]}
    spec = files.get(role)
    if spec is None:
        raise ValueError(f"未知 SeedVR2 文件角色：{role}（只支持 {'/'.join(files)}）")
    p = Path(path)
    expected_size = int(spec["size_bytes"])
    prefix = str(spec["sha256_prefix"])
    suffix = str(spec["sha256_suffix"])
    base = {
        "role": role,
        "expected_size_bytes": expected_size,
        "expected_sha256_prefix": prefix,
        "expected_sha256_suffix": suffix,
        "hash_status": "prefix_only_full_pending",
        "unverified": True,
    }
    if not p.is_file():
        return {**base, "ok": False, "error": f"文件不存在：{p}", "size_match": False, "prefix_match": False, "actual_sha256": ""}
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    size = p.stat().st_size
    size_match = size == expected_size
    prefix_match = actual.startswith(prefix.lower()) and actual.endswith(suffix.lower())
    return {
        **base,
        "ok": size_match and prefix_match,
        "path": str(p),
        "size_bytes": size,
        "size_match": size_match,
        "actual_sha256": actual,
        "prefix_match": prefix_match,
        "note": "完整 SHA-256 待补核：这里只核对精确字节数与 8 位前缀 + 4 位后缀（与真机回传一致）。",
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
    "unverified_note": "加载参数与 5 位中文音色按官方/社区核实；真机权重推理与串行切换时序待本机实测（#238 口径：Kokoro v1.1-zh 已是正式中文配音路线，不阻塞 v4.3.0，Release 说明里如实写清未实测）。",
    "load_params": dict(QWEN3_TTS_17B_LOAD_PARAMS),
    "voices": [dict(v) for v in QWEN3_TTS_CHINESE_VOICES],
    "instruct_supported": True,
    "instruct_note": "只有 1.7B 支持 instruct 情绪/语气指令；0.6B 会忽略 instruct。",
    "native_audio": {"sample_rate": TTS_NATIVE_SAMPLE_RATE, "channels": 1},
    "mix": {"sample_rate": MIX_SAMPLE_RATE, "loudnorm": LOUDNORM_FILTER},
    "serial": "必须通过现有 GpuMutex（task=audio）与生图/生视频严格串行，杜绝 8GB OOM。",
    "size_note": "1.7B-CustomVoice 权重约 3.83GB + tokenizer 约 0.68GB ≈ 4.52GB。",
}

# Kokoro v1.1-zh 已装好的外部独立环境（向导/体检自动识别用；可用 config 或环境变量覆盖）
KOKORO_V1_1_ZH_VENV = "E:\\muse\\kokoro-venv"
KOKORO_V1_1_ZH_MODEL_DIR = "E:\\muse\\kokoro-model"

KOKORO_V1_1_ZH: dict[str, Any] = {
    "id": "kokoro_v1_1_zh",
    "name": "Kokoro-82M v1.1-zh（CPU 批量草稿，Apache-2.0）",
    "repo": "hexgrad/Kokoro-82M-v1.1-zh",
    "license": "Apache-2.0",
    "kind": "cpu",
    "size_note": "约 327MB；纯 CPU 不占显存（与生图/生视频不抢显存，但配音任务仍走 audio 互斥标记）。",
    "native_audio": {"sample_rate": TTS_NATIVE_SAMPLE_RATE, "channels": 1},
    "mix": {"sample_rate": MIX_SAMPLE_RATE, "loudnorm": LOUDNORM_FILTER},
    "status": VERIFIED_REAL_DEVICE,
    "installed": True,
    "tested": True,
    "install": {
        "venv": KOKORO_V1_1_ZH_VENV,
        "python": "3.11",
        "packages": {"kokoro": "0.9.4", "misaki[zh]": "已装", "jieba": "0.42.1"},
        "jieba_size_bytes": 19214172,
        "jieba_sha256": "与 PyPI 官方一致",
        "model_dir": KOKORO_V1_1_ZH_MODEL_DIR,
        "model_size_mb": 312.1,
    },
    "real_device": {
        "date": REAL_DEVICE_DATE_1231,
        "device": "RTX 5070 Laptop 8GB（CUDA）",
        "voice": "zf_001",
        "duration_s": 4.9,
        "output": "E:\\成品\\kokoro_sample_20261231.wav",
        "output_bytes": 235244,
        "elapsed_s": 29.5,
        "summary": "中文样音 4.9s / 235,244 B，音色 zf_001，含模型加载总耗时 29.5 秒（CUDA）。",
    },
    "verified_note": (
        "2026-12-31 真机：E:\\muse\\kokoro-venv（Python 3.11）已装 kokoro 0.9.4 + misaki[zh] + 真 jieba 0.42.1"
        "（19,214,172 B，SHA-256 与 PyPI 一致）及模型 312.1MB；中文样音 E:\\成品\\kokoro_sample_20261231.wav"
        "（zf_001，4.9s，235,244 B，CUDA 总耗时 29.5s）。"
    ),
}


def instruct_supported_by(model: str) -> bool:
    """只有 Qwen3-TTS 1.7B 支持 instruct 情绪指令；0.6B 会忽略。"""
    low = str(model or "").lower()
    return "1.7b" in low


# ============================================================
# 5) 待真机填报的占位预设（绝不写假数据）—— 2026-12-31 已清零
# ============================================================
PENDING_PRESETS: list[dict[str, Any]] = []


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
            "verified_presets": VERIFIED_PRESETS,
            "video_lora_defaults": VIDEO_LORA_DEFAULTS,
            "video_lora_folder": f"loras/{VIDEO_LORA_SUBDIR}/",
            "video_lora_settings_field": "activated_loras",
            "real_device_date": REAL_DEVICE_DATE,
            "real_device_date_latest": REAL_DEVICE_DATE_1231,
            "unverified": True,
        }
    )
