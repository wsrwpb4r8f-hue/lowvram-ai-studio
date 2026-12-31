"""模型中心：Hugging Face（hf-mirror 可切官方）与 Civitai 搜索、8GB 适配评级、模型清单、下载任务管理。"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from .downloader import (
    DownloadTask,
    PickleBlockedError,
    auth_headers,
    check_space,
    download_with_resume,
    is_pickle_risky,
    pickle_warning,
    target_folder,
)
from .templates import MODEL_FACTS


# ---------------- 8GB 适配评级 ----------------
def rate_for_8gb(*, size_bytes: int = 0, filename: str = "", base_model: str = "", kind: str = "checkpoint", quant: str = "") -> dict:
    """根据文件大小/格式给出 8GB 显存适配评级：recommended / caution / too_big。"""
    gb = size_bytes / 1e9 if size_bytes else 0.0
    name = (filename + " " + quant).lower()
    base = (base_model or "").lower()
    quantized = any(k in name for k in ("fp8", "gguf", "q4", "q5", "q8", "nf4", "int8", "int4", "fp4", "q2", "q3"))
    is_pickle = is_pickle_risky(filename) if filename else False
    # 超大基础模型
    if any(k in base for k in ("flux.1 dev", "flux.1-dev", "flux.2 dev", "sd3.5 large", "hunyuan", "wan 2.2 14b", "qwen image")) and not quantized:
        return {"level": "too_big", "label": "8GB 不适合（标红不推荐）", "reason": f"底模 {base_model} 远超 8GB 显存，需要 16GB+ 或重度量化/卸载，速度很慢"}
    if gb >= 12:
        return {"level": "too_big", "label": "8GB 不适合（标红不推荐）", "reason": f"文件约 {gb:.1f}GB，加载后显存需求远超 8GB"}
    if gb >= 7.5:
        return {"level": "caution", "label": "8GB 勉强（需低显存/卸载）", "reason": f"文件约 {gb:.1f}GB，8GB 显存需开启低显存与卸载，速度较慢"}
    if gb >= 3.0:
        if quantized or gb <= 7.0:
            return {"level": "recommended", "label": "8GB 适合", "reason": f"文件约 {gb:.1f}GB，SDXL/FLUX 量化档在 8GB 上可跑（约 1MP 分辨率）"}
        return {"level": "caution", "label": "8GB 勉强", "reason": f"文件约 {gb:.1f}GB"}
    if gb > 0:
        if is_pickle:
            return {"level": "caution", "label": "8GB 适合（但为 pickle 格式，注意安全）", "reason": f"文件约 {gb:.2f}GB；.ckpt/.pt/.pth 属 pickle，需二次确认"}
        return {"level": "recommended", "label": "8GB 适合", "reason": f"文件约 {gb:.2f}GB，显存占用小"}
    return {"level": "caution", "label": "未知（先看详情）", "reason": "没有拿到文件大小，点详情查看或下载前再评估"}


# v4.3.0：SDXL（sdxl_base / animagine_xl_4）不再进入默认下载推荐清单；
# 旧配置里的 sdxl_checkpoint 仍可读（MODEL_FACTS 保留兼容），但不再推荐新下载。
LEGACY_COMPAT_MODEL_KEYS = ("sdxl_base", "animagine_xl_4")


# ---------------- 内置模型下载清单（不预下载） ----------------
def build_catalog(config) -> list[dict]:
    hf = config.hf_endpoint
    items = [
        {
            "key": "flux2_klein_4b_unet",
            "name": "FLUX.2 [klein] 4B FP8（扩散模型 unet）",
            "purpose": "写实人像 / 电商产品 / 电影感 模板底模（4 步蒸馏）",
            "size": "约 4GB",
            "size_bytes": 4_000_000_000,
            "source": "https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
            "mirror_url": f"{hf}/black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b-fp8.safetensors",
            "license": "Apache-2.0",
            "target_folder": "diffusion_models",
            "filename": "flux-2-klein-4b-fp8.safetensors",
            "vram_8gb": rate_for_8gb(size_bytes=4_000_000_000, filename="flux-2-klein-4b-fp8.safetensors", base_model="FLUX.2 klein 4B"),
            "note": "若显存紧张可找社区 GGUF Q4_K_M（约 2.6GB）版本",
        },
        {
            "key": "flux2_klein_clip",
            "name": "Qwen3-4B 文本编码器（FLUX.2 klein 4B 专用）",
            "purpose": "FLUX.2 klein 4B 的 CLIPLoader(type=flux2) 文本编码器",
            "size": "FP8 约 5.6GB",
            "size_bytes": 5_600_000_000,
            "source": "https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-4b",
            "mirror_url": f"{hf}/Comfy-Org/vae-text-encorder-for-flux-klein-4b/resolve/main/text_encoders/qwen_3_4b.safetensors",
            "license": "Apache-2.0（Qwen3 系列，见模型卡）",
            "target_folder": "text_encoders",
            "filename": "qwen_3_4b.safetensors",
            "vram_8gb": rate_for_8gb(size_bytes=5_600_000_000, filename="qwen_3_4b.safetensors", base_model="Qwen3 4B text encoder", quant="fp8"),
            "note": "注意：4B 模型必须配 qwen_3_4b，不要用 9B 的 qwen_3_8b；仓库名拼写以 Comfy-Org 官方页为准",
        },
        {
            "key": "flux2_vae",
            "name": "FLUX.2 VAE（flux2-vae）",
            "purpose": "FLUX.2 系列解码 VAE",
            "size": "约 0.3GB",
            "size_bytes": 330_000_000,
            "source": "https://huggingface.co/Comfy-Org/vae-text-encorder-for-flux-klein-4b",
            "mirror_url": f"{hf}/Comfy-Org/vae-text-encorder-for-flux-klein-4b/resolve/main/vae/flux2-vae.safetensors",
            "license": "Apache-2.0（随 FLUX.2 klein 4B）",
            "target_folder": "vae",
            "filename": "flux2-vae.safetensors",
            "vram_8gb": rate_for_8gb(size_bytes=330_000_000, filename="flux2-vae.safetensors"),
            "note": "",
        },
        {
            "key": "flux2_klein_4b_gguf_q4",
            "name": "FLUX.2 [klein] 4B GGUF Q4_K_M（2.6GB，省显存量化版）",
            "purpose": "写实人像 / 电商产品 / 电影感模板的轻量底模（4 步蒸馏）",
            "size": "约 2.6GB",
            "size_bytes": 2_600_000_000,
            "source": "https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF",
            "mirror_url": f"{hf}/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_K_M.gguf",
            "license": "Apache-2.0",
            "target_folder": "gguf_unet",
            "filename": "flux-2-klein-4b-Q4_K_M.gguf",
            "vram_8gb": {"level": "recommended", "label": "8GB 适合（第三方估算总需求 ≈ 4.4GB）", "reason": "Q4_K_M 权重 2.6GB + 工作内存约 1GB + 系统预留 0.8GB；质量 good，细节/文字略有损失（vramready.com 2026-10 口径，非基准，未验证）"},
            "note": "需 ComfyUI-GGUF 自定义节点（city96）的 UnetLoaderGGUF，文件放 ComfyUI/models/unet/；文本编码器可继续用 qwen_3_4b.safetensors 或 Qwen3-4B GGUF（CLIPLoaderGGUF）；VAE 仍为 flux2-vae.safetensors。工作台内置 FLUX 工作流用 UNETLoader（safetensors）——GGUF 版需在 ComfyUI 原生模板使用（工作台未内置 GGUF 工作流，未验证）",
        },
        {
            "key": "zimage_turbo_nvfp4",
            "name": "Z-Image Turbo NVFP4（4.5GB，RTX 50 系 Blackwell 专用 4-bit）",
            "purpose": "8 步快速生图（6B S3-DiT，中英文文字渲染强）",
            "size": "约 4.5GB",
            "size_bytes": 4_510_000_000,
            "source": "https://docs.comfy.org/tutorials/image/z-image/z-image-turbo",
            "mirror_url": f"{hf}/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_nvfp4.safetensors",
            "license": "Apache-2.0（Tongyi-MAI/Z-Image-Turbo）",
            "target_folder": "diffusion_models",
            "filename": "z_image_turbo_nvfp4.safetensors",
            "vram_8gb": {"level": "recommended", "label": "8GB 适合（仅限 RTX 50 系 Blackwell；文本编码器另算）", "reason": "4.51GB NVFP4 主干 + 文本编码器（qwen_3_4b 可换 fp8 5.63GB / fp4 3.48GB）+ ae.safetensors(335MB)，ComfyUI 自动卸载下 8GB 可跑（第三方估算，未验证）"},
            "note": "NVFP4 是 Blackwell（RTX 50 系）专属格式；还需 qwen_3_4b 文本编码器（text_encoders/）与 ae.safetensors（Flux 1 VAE，vae/）；ComfyUI 原生 Z-Image 模板（约需 v0.36+ 模板，现最新 v0.50）；工作台未内置 Z-Image 工作流（未验证，等本机实测）",
        },
        {
            "key": "realesrgan_x4plus",
            "name": "RealESRGAN x4plus 放大模型（默认，可商用）",
            "purpose": "放大修复 / 电商图 4 倍放大",
            "size": "约 63.9MB",
            "size_bytes": 64_000_000,
            "source": "https://github.com/xinntao/Real-ESRGAN",
            "mirror_url": f"{hf}/lllyasviel/Annotators/resolve/main/RealESRGAN_x4plus.pth",
            "license": "BSD-3-Clause",
            "target_folder": "upscale_models",
            "filename": "RealESRGAN_x4plus.pth",
            "vram_8gb": rate_for_8gb(size_bytes=64_000_000, filename="RealESRGAN_x4plus.pth", kind="upscale"),
            "note": ".pth 为 pickle 格式，下载时需二次确认；HF 上的 lllyasviel/Annotators 镜像副本与官方发布字节一致（以 SHA256 为准）",
        },
        {
            "key": "4x_ultrasharp",
            "name": "4x-UltraSharp 放大模型（非商用许可）",
            "purpose": "更锐利的 4 倍放大（可选）",
            "size": "约 63.9MB（.pth）/ 66.9MB（.safetensors）",
            "size_bytes": 64_000_000,
            "source": "https://huggingface.co/Kim2091/UltraSharp",
            "mirror_url": f"{hf}/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.safetensors",
            "license": "CC BY-NC-SA 4.0（非商用！）",
            "target_folder": "upscale_models",
            "filename": "4x-UltraSharp.safetensors",
            "vram_8gb": rate_for_8gb(size_bytes=67_000_000, filename="4x-UltraSharp.safetensors", kind="upscale"),
            "note": "许可证为非商用（NC），商用项目请用 RealESRGAN",
        },
        {
            "key": "seedvr2_3b_int8",
            "name": "SeedVR2 3B int8 ConvRot（视频原生放大主模，ComfyUI v0.28+ 内置节点）",
            "purpose": "SeedVR2 3B 原生视频放大（需配 seedvr2_ema_vae_fp16 与 ComfyUI ≥ v0.28.0）",
            "size": "约 3.46GB（真机实测 3,458,259,704 bytes）",
            "size_bytes": 3_458_259_704,
            "source": "https://huggingface.co/Comfy-Org/SeedVR2",
            "mirror_url": f"{hf}/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
            "license": "Apache-2.0",
            "target_folder": "diffusion_models",
            "filename": "seedvr2_3b_int8_convrot.safetensors",
            "sha256_prefix": "c3dec8bc…a157",
            "hash_status": "prefix_only_full_pending",
            "download_status": "verified_real_device",
            "vram_8gb": rate_for_8gb(size_bytes=3_458_259_704, filename="seedvr2_3b_int8_convrot.safetensors", quant="int8"),
            "note": "2026-12-30 真机：下载路径不要带 split_files/ 前缀（旧路径实测 404）。字节数 3,458,259,704 已核对，SHA-256 前缀 c3dec8bc…a157 已核（完整哈希待补核）；放 ComfyUI/models/diffusion_models/。可选 NVFP4 备选 seedvr2_3b_nvfp4.safetensors（2.00GB，同目录）。2026-12-31 真机放大实测通过（832×480→1664×960，稳态 3.1s/帧、冷跑 12.1s、显存峰值 5876 MiB）。",
        },
        {
            "key": "seedvr2_3b_vae",
            "name": "SeedVR2 VAE fp16（SeedVR2 3B 配套 VAE）",
            "purpose": "SeedVR2 3B 原生视频放大的配套 VAE",
            "size": "约 501MB（真机实测 501,324,814 bytes）",
            "size_bytes": 501_324_814,
            "source": "https://huggingface.co/Comfy-Org/SeedVR2",
            "mirror_url": f"{hf}/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors",
            "license": "Apache-2.0",
            "target_folder": "vae",
            "filename": "seedvr2_ema_vae_fp16.safetensors",
            "sha256_prefix": "20678548…2ca1",
            "hash_status": "prefix_only_full_pending",
            "download_status": "verified_real_device",
            "vram_8gb": rate_for_8gb(size_bytes=501_324_814, filename="seedvr2_ema_vae_fp16.safetensors"),
            "note": "2026-12-30 真机：下载路径不要带 split_files/ 前缀（旧路径实测 404）。字节数 501,324,814 已核对，SHA-256 前缀 20678548…2ca1 已核（完整哈希待补核）；放 ComfyUI/models/vae/。",
        },
        {
            "key": "minimax_h3",
            "name": "MiniMax H3 FL2VA Pruned 20B（由 WanGP 管理）",
            "purpose": "生视频模板（文生视频 / 图生视频）",
            "size": "由 WanGP 首次使用时下载（约 20B 参数，分片文件）",
            "size_bytes": 0,
            "source": "https://huggingface.co/DeepBeepMeep/MiniMax-H3",
            "mirror_url": "",
            "license": "MiniMax H3 Community License Agreement（注意地域条款差异，见 REPORT）",
            "target_folder": "WanGP 管理（不放进 ComfyUI models）",
            "filename": "",
            "vram_8gb": {"level": "caution", "label": "8GB 偏紧（5 秒约 5–6GB；15 秒 8–9GB）", "reason": "WanGP docs/CHANGELOG：5s(124 帧) 约 5–6GB，15s@832x480 约 8–9GB；8GB 笔记本建议 5 秒 + --profile 4.5/5。未验证，等本机实测"},
            "note": "在 WanGP 首次选择 MiniMax H3 时按其提示下载，或提前在 WanGP 界面点下载；工作台不代下大模型",
        },
    ]
    return items


# ---------------- 搜索 ----------------
def normalize_hf_model(item: dict) -> dict:
    mid = item.get("id") or item.get("modelId") or ""
    tags = item.get("tags") or []
    return {
        "source": "hf",
        "id": mid,
        "name": mid.split("/")[-1] if mid else "",
        "author": mid.split("/")[0] if "/" in mid else "",
        "downloads": item.get("downloads", 0),
        "likes": item.get("likes", 0),
        "tags": tags[:10],
        "url": f"https://huggingface.co/{mid}",
        "raw": item,
    }


def normalize_civitai_model(item: dict) -> dict:
    versions = item.get("modelVersions") or []
    v0 = versions[0] if versions else {}
    files = v0.get("files") or []
    f0 = files[0] if files else {}
    stats = item.get("stats") or {}
    size_kb = f0.get("sizeKB") or 0
    return {
        "source": "civitai",
        "id": str(item.get("id", "")),
        "name": item.get("name", ""),
        "author": (item.get("creator") or {}).get("username", ""),
        "type": item.get("type", ""),
        "base_model": v0.get("baseModel", ""),
        "downloads": stats.get("downloadCount", 0),
        "likes": stats.get("thumbsUpCount", 0),
        "url": f"https://civitai.com/models/{item.get('id')}",
        "version_name": v0.get("name", ""),
        "trained_words": v0.get("trainedWords") or [],
        "files": [
            {
                "name": f.get("name"),
                "size_bytes": int((f.get("sizeKB") or 0) * 1024),
                "type": f.get("type"),
                "download_url": f.get("downloadUrl"),
                "sha256": (f.get("hashes") or {}).get("SHA256"),
                "pickle_scan": f.get("pickleScanResult"),
            }
            for f in files[:4]
        ],
        "rating": rate_for_8gb(
            size_bytes=int(size_kb * 1024),
            filename=f0.get("name", ""),
            base_model=v0.get("baseModel", ""),
            kind=item.get("type", ""),
        ),
        "license": "以模型页为准（Civitai 无可靠官方国内镜像）",
    }


class ModelCenter:
    def __init__(self, config, client_factory: Callable[[], httpx.Client] | None = None):
        self.config = config
        self._client_factory = client_factory
        self.downloads: dict[str, DownloadTask] = {}
        self._threads: dict[str, Any] = {}
        self._cancel_flags: dict[str, bool] = {}

    def _make_client(self, proxy: str | None = None) -> httpx.Client:
        if self._client_factory is not None:
            return self._client_factory()
        kwargs: dict[str, Any] = {"follow_redirects": True, "timeout": httpx.Timeout(30.0, read=60.0)}
        if proxy:
            kwargs["proxy"] = proxy
        return httpx.Client(**kwargs)

    # ---- HF 搜索 ----
    def search_hf(self, query: str, limit: int = 12) -> list[dict]:
        endpoint = self.config.hf_endpoint
        params = {"search": query, "limit": int(limit), "sort": "downloads", "direction": -1}
        headers = auth_headers(endpoint + "/api/models", hf_token=self.config.get("network.hf_token", ""))
        try:
            with self._make_client() as cli:
                r = cli.get(f"{endpoint}/api/models", params=params, headers=headers)
                r.raise_for_status()
                data = r.json()
            return [normalize_hf_model(x) for x in data if isinstance(x, dict)]
        except Exception as exc:
            raise RuntimeError(f"搜索 Hugging Face 失败（{endpoint}）：{exc}") from exc

    def hf_model_files(self, repo_id: str) -> list[dict]:
        """取某个 HF 仓库的文件列表与大小（?blobs=true）。"""
        repo_id = validate_repo_id(repo_id)
        endpoint = self.config.hf_endpoint
        headers = auth_headers(endpoint + f"/api/models/{repo_id}", hf_token=self.config.get("network.hf_token", ""))
        with self._make_client() as cli:
            r = cli.get(f"{endpoint}/api/models/{repo_id}", params={"blobs": "true"}, headers=headers)
            r.raise_for_status()
            data = r.json()
        out = []
        for s in data.get("siblings") or []:
            name = s.get("rfilename") or ""
            size = s.get("size") or 0
            lfs = (s.get("lfs") or {}).get("size") or size
            out.append(
                {
                    "name": name,
                    "size_bytes": int(lfs or 0),
                    "download_url": f"{endpoint}/{repo_id}/resolve/main/{name}",
                    "sha256": (s.get("lfs") or {}).get("sha256") or (s.get("lfs") or {}).get("oid"),
                    "risky": is_pickle_risky(name),
                    "rating": rate_for_8gb(size_bytes=int(lfs or 0), filename=name),
                }
            )
        return out

    # ---- Civitai 搜索 ----
    def search_civitai(self, query: str, limit: int = 12) -> list[dict]:
        base = str(self.config.get("network.civitai_base", "https://civitai.com")).rstrip("/")
        proxy = self.config.get("network.civitai_proxy", "") or None
        headers = auth_headers(base + "/api/v1/models", civitai_api_key=self.config.get("network.civitai_api_key", ""))
        params = {"query": query, "limit": int(limit), "types": "Checkpoint,LORA,Upscaler", "nsfw": "false", "sort": "Most Downloaded"}
        try:
            with self._make_client(proxy) as cli:
                r = cli.get(f"{base}/api/v1/models", params=params, headers=headers)
                r.raise_for_status()
                data = r.json()
            items = data.get("items") if isinstance(data, dict) else data
            return [normalize_civitai_model(x) for x in (items or []) if isinstance(x, dict)]
        except Exception as exc:
            raise RuntimeError(
                f"搜索 Civitai 失败（{base}）：{exc}。Civitai 国内无可靠官方镜像：可在「设置 → 网络」填写自己的代理地址和 API Key（只存本机 config.local.json）。"
            ) from exc

    # ---- 下载 ----
    def start_download(self, *, url: str, filename: str, model_type: str = "checkpoint", expected_sha256: str = "", size_bytes: int = 0, allow_risky: bool = False) -> dict:
        validate_download_url(url)
        filename = Path(filename).name
        if not filename:
            raise DownloadError_("filename 不能为空")
        if is_pickle_risky(filename) and not allow_risky:
            raise PickleBlockedError(filename, pickle_warning(filename))
        models_root = Path(self.config.get("paths.models_root"))
        dest = target_folder(models_root, model_type, filename) / filename
        space = check_space(dest.parent, size_bytes)
        if not space["ok"]:
            raise RuntimeError(space["message"])
        task = DownloadTask(uuid.uuid4().hex[:10], url, dest, filename)
        task.expected_sha256 = expected_sha256 or ""
        task.total = size_bytes or 0
        task.message = "排队中"
        self.downloads[task.id] = task
        self._cancel_flags[task.id] = False
        import threading

        t = threading.Thread(target=self._run_download, args=(task,), daemon=True)
        self._threads[task.id] = t
        t.start()
        return task.to_dict()

    def _run_download(self, task: DownloadTask) -> None:
        task.status = "downloading"
        task.message = "下载中（支持断点续传）"
        hdrs = auth_headers(task.url, hf_token=self.config.get("network.hf_token", ""), civitai_api_key=self.config.get("network.civitai_api_key", ""))
        proxy = (self.config.get("network.civitai_proxy", "") or None) if "civitai.com" in task.url else None
        cli = self._make_client(proxy)

        def on_prog(got, total):
            task.downloaded = got
            if total:
                task.total = total

        try:
            res = download_with_resume(
                task.url,
                task.dest,
                client=cli,
                headers=hdrs,
                expected_sha256=task.expected_sha256 or None,
                on_progress=on_prog,
                cancel_check=lambda: self._cancel_flags.get(task.id, False),
            )
            task.sha256 = res.get("sha256", "")
            if res.get("ok"):
                task.status = "done"
                task.message = res.get("message", "完成")
                # v2.0：装完自动冒烟测试（只读校验文件头/完整性，不加载模型；失败不推翻下载结果）
                try:
                    task.smoke = smoke_test_file(task.dest, task.filename)
                    if not task.smoke.get("ok"):
                        task.message += "；自动冒烟测试异常：" + str(task.smoke.get("detail", ""))
                except Exception as exc:
                    task.smoke = {"ok": False, "detail": f"冒烟测试出错：{exc}"}
            elif res.get("error") == "cancelled":
                task.status = "cancelled"
                task.message = res.get("message", "已取消")
            else:
                task.status = "failed"
                task.error = res.get("message", "失败")
                task.message = task.error
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
            task.message = f"下载失败：{exc}"
        finally:
            task.finished_at = time.time()
            try:
                cli.close()
            except Exception:
                pass

    def cancel_download(self, task_id: str) -> bool:
        if task_id in self._cancel_flags:
            self._cancel_flags[task_id] = True
            return True
        return False

    def list_downloads(self) -> list[dict]:
        return [t.to_dict() for t in self.downloads.values()]


class DownloadError_(Exception):
    pass


_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*(?:/[A-Za-z0-9][A-Za-z0-9_.\-]*)?$")


def validate_repo_id(repo_id: str) -> str:
    """校验 Hugging Face 仓库 id（如 black-forest-labs/FLUX.2-klein-4B），阻断路径注入。"""
    rid = str(repo_id or "").strip()
    if not rid or len(rid) > 120 or ".." in rid or not _REPO_ID_RE.match(rid):
        raise ValueError("仓库名不合法（应为 作者/仓库名，只能包含字母数字 . _ -）")
    return rid


def validate_download_url(url: str) -> str:
    """只允许 http/https 下载地址（拒绝 file:// 等本地协议）。"""
    u = str(url or "").strip()
    p = urlparse(u)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError("下载地址只支持 http:// 或 https:// 链接")
    return u


# ---------------- 下载完成后的自动冒烟测试（只读、不加载模型） ----------------
def smoke_test_file(path: str | Path, filename: str = "") -> dict:
    """按文件类型做最小校验：
    - .safetensors：头部可解析 + 文件长度与声明一致（doctor.safetensors_info）；LoRA 还回报架构/触发词。
    - .gguf：魔数 GGUF + 版本号合理 + 文件大小 > 10MB。
    - 其他：文件存在且非空。
    注意：这不等于「模型能加载」；真实加载需 ComfyUI/WanGP 本机实测（未验证，等本机实测）。
    """
    from . import doctor

    p = Path(path)
    name = filename or p.name
    out: dict[str, Any] = {"ok": False, "kind": "unknown", "filename": name, "detail": "", "unverified": True}
    try:
        if not p.exists() or p.stat().st_size == 0:
            out["detail"] = "文件不存在或为空"
            return out
        ext = p.suffix.lower()
        size = p.stat().st_size
        if ext == ".safetensors":
            info = doctor.safetensors_info(p)
            out["kind"] = "safetensors"
            out["size_bytes"] = size
            out["tensors"] = info.get("tensors")
            out["ok"] = bool(info.get("ok"))
            out["detail"] = "safetensors 头部完整" if info.get("ok") else str(info.get("error") or "头部校验失败")
            if out["ok"] and "lora" in name.lower():
                try:
                    from .lora_library import infer_architecture, read_safetensors_header

                    hdr = read_safetensors_header(p)
                    arch = infer_architecture(hdr.get("metadata") or {}, name, hdr.get("tensor_keys"))
                    out["architecture"] = arch["label"]
                    out["lora_header_ok"] = bool(hdr.get("ok"))
                except Exception:
                    pass
            return out
        if ext == ".gguf":
            out["kind"] = "gguf"
            out["size_bytes"] = size
            with open(p, "rb") as f:
                head = f.read(8)
            if head[:4] != b"GGUF":
                out["detail"] = "不是 GGUF 文件（魔数不对）"
                return out
            ver = int.from_bytes(head[4:8], "little")
            ok = 1 <= ver <= 5 and size > 10 * 1024 * 1024
            out["ok"] = ok
            out["gguf_version"] = ver
            out["detail"] = f"GGUF 魔数正确（版本 {ver}，{round(size / 1e6, 1)}MB）" if ok else f"GGUF 异常（版本 {ver}，{size} 字节）"
            return out
        out["kind"] = ext.lstrip(".") or "file"
        out["size_bytes"] = size
        out["ok"] = size > 0
        out["detail"] = "文件存在且非空（该格式不做深度校验）"
        return out
    except Exception as exc:
        out["detail"] = f"冒烟测试出错：{exc}"
        return out


def find_downloaded_model(config, filename: str, model_type: str = "") -> Path | None:
    """在 models_root 对应子目录里找已下载文件（只读）。"""
    models_root = Path(config.get("paths.models_root", ""))
    cands = [target_folder(models_root, model_type, filename) / filename] if model_type else []
    cands.append(models_root / filename)
    for c in cands:
        if c.exists():
            return c
    return None
