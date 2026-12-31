"""配置管理：本地 config.local.json（被 .gitignore 排除，含密钥，绝不入库）。"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

APP_NAME = "低显存 AI 工作台"
VERSION = "4.3.2"

SECRET_KEYS = ("civitai_api_key", "hf_token")

# v4.3.0：子进程缓存/临时环境变量全名单（必须纯 ASCII）。
# 2026-12-30 真机（SSH 会话编码）：TRITON_CACHE_DIR 指向中文路径时，经 GBK 传递会把 WanGP 整个弄挂；
# 改成纯英文 E:\muse\triton-cache 后正常 → 工作台统一兜底到 E:\lowvram-studio\cache\triton。
CACHE_ENV_KEYS = (
    "HF_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "PIP_CACHE_DIR",
    "UV_CACHE_DIR",
    "TORCH_HOME",
    "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "CUDA_CACHE_PATH",
    "GRADIO_TEMP_DIR",
    "XDG_CACHE_HOME",
    "MPLCONFIGDIR",
    "npm_config_cache",
    "PYTHONPYCACHEPREFIX",
    "TEMP",
    "TMP",
    "TMPDIR",
)
TEMP_ENV_KEYS = ("TEMP", "TMP", "TMPDIR")


def non_ascii_cache_vars(env: dict | None) -> list[str]:
    """返回 env 里值含非 ASCII 字符的缓存/临时环境变量名（v4.3.0 坑点自检）。"""
    bad: list[str] = []
    for k in CACHE_ENV_KEYS:
        v = (env or {}).get(k)
        if v is not None and not str(v).isascii():
            bad.append(k)
    return bad


def _fill_dynamic_defaults(cfg: dict) -> dict:
    """把空白的路径字段按 work_root 填好。"""
    wr = Path(cfg["work_root"])
    paths = cfg["paths"]
    if not paths.get("output_dir"):
        # Windows 下按用户要求默认 E:\成品；其他平台放在 work_root 下
        paths["output_dir"] = "E:\\成品" if os.name == "nt" else str(wr / "成品")
    if not paths.get("cache_root"):
        paths["cache_root"] = str(wr / "缓存")
    if not paths.get("temp_dir"):
        paths["temp_dir"] = str(wr / "临时")
    if not paths.get("backup_dir"):
        paths["backup_dir"] = str(wr / "备份")
    if not paths.get("data_dir"):
        paths["data_dir"] = str(wr / "数据")
    if not paths.get("models_root"):
        # E 盘里已有的模型目录（用户可改）；仅作为下载建议位置与探测提示
        paths["models_root"] = "E:\\models" if os.name == "nt" else str(wr / "models")
    if not paths.get("loras_dir"):
        paths["loras_dir"] = str(Path(paths["models_root"]) / "loras")
    return cfg


def default_work_root() -> str:
    env = os.environ.get("LOWVRAM_STUDIO_WORK_ROOT")
    if env:
        return env
    if os.name == "nt":
        for letter in ("E", "D", "F", "G"):
            if Path(f"{letter}:\\").exists():
                return f"{letter}:\\低显存AI工作台"
        return "E:\\低显存AI工作台"
    return str(Path.home() / ".lowvram-ai-studio")


DEFAULT_CONFIG: dict[str, Any] = {
    "version": 1,
    "work_root": "",
    "comfyui": {
        "path": "",
        "python": "",
        "url": "http://127.0.0.1:8188",
        "port": 8188,
        "auto_start": True,
        "extra_args": [],
        # 可选的模型文件名覆盖（本机 ComfyUI 里的真实文件名）
        "model_files": {
            "sdxl_checkpoint": "",
            "flux_klein_unet": "flux-2-klein-4b-fp8.safetensors",
            "flux_klein_clip": "qwen_3_4b.safetensors",
            "flux_klein_vae": "flux2-vae.safetensors",
            "upscale_model": "RealESRGAN_x4plus.pth",
            # v3.0：进阶引擎的模型文件名
            "flux_gguf_unet": "flux-2-klein-4b-Q4_K_M.gguf",
            "flux_gguf_clip": "qwen_3_4b.safetensors",
            "zimage_unet": "z_image_turbo_nvfp4.safetensors",
            "zimage_clip": "qwen_3_4b_fp8_mixed.safetensors",
            "zimage_vae": "ae.safetensors",
        },
    },
    "wangp": {
        "path": "",
        "python": "",
        "script": "wgp.py",
        "extra_args": [],
    },
    "paths": {
        "output_dir": "",
        "cache_root": "",
        "temp_dir": "",
        "backup_dir": "",
        "data_dir": "",
        "models_root": "",
        "comfy_models_dir": "",
        "loras_dir": "",
        "ffmpeg": "",
        "ffprobe": "",
    },
    "network": {
        "use_hf_mirror": True,
        "hf_mirror": "https://hf-mirror.com",
        "hf_official": "https://huggingface.co",
        "hf_token": "",
        "pypi_index": "https://pypi.tuna.tsinghua.edu.cn/simple",
        "civitai_base": "https://civitai.com",
        "civitai_proxy": "",
        "civitai_api_key": "",
    },
    "gpu": {
        "profile": "8gb",
        "vram_gb": 8.0,
        "required_free_mb": 6500,
        "release_timeout_s": 25,
    },
    "video": {
        "model_type": "minimax_h3_fl2va_pruned",
        "resolution": "832x480",
        "frames": 124,
        "steps": 8,
        "fps": 24,
        "profile": "4",
        "smart_inputs_chunker": "auto",
        "unverified": True,
    },
    "generation": {
        "auto_upscale": False,
        "quality_tags": True,
        "auto_translate_zh": True,
        "online_translate": False,
        "default_aspect": "1:1",
    },
    "lan": {
        "enabled": False,
        "port": 8765,
        "password_hash": "",
        "password_salt": "",
    },
    "night_queue": {
        "shutdown_when_done": False,
    },
    # ---- v2.0.0 新增 ----
    "reverse": {
        "backend": "auto",  # auto / wd14_vit_v3 / florence2 / external
        "threshold": 0.35,
        "include_character": False,
        "max_tags": 30,
        "force_cpu": True,  # 强制 onnxruntime CPUExecutionProvider，不与 8GB 显存互斥抢卡
        "wd14_dir": "",
        "florence_dir": "",
    },
    "bridge": {
        "enabled": False,  # 默认关闭
        "token": "",  # 自动生成，存 config.local.json；public_dict 里打码
        "token_created_at": 0,
        "rate_limit_per_min": 20,
        "max_queue": 8,
        "url_expire_s": 6 * 3600,
        "sync_timeout_s": 600,
    },
    "storyboard": {
        "default_style": "cinematic",
        "max_shots": 8,
        "transition": "fade",
        "transition_duration": 0.5,
    },
    "experimental": {
        "nunchaku_fp4": False,
        "cachedit": False,
        "sageattention2": False,
    },
    # ---- v3.0.0 新增 ----
    "audio": {
        "tts_backend": "auto",  # auto / qwen3_tts / kokoro_onnx / custom_command
        "voice": "Vivian",
        "language": "Chinese",
        "instruct": "",
        "bgm_volume": 0.25,
        "loudnorm": True,
        "qwen": {
            "python": "",  # 装了 qwen-tts 的那个 python.exe
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "mode": "",  # custom / design / clone（空=按模型名判断）
            "speaker": "Vivian",
            "instruct": "",
            "ref_audio": "",
            "ref_text": "",
            "x_vector_only": False,
            "device": "cuda:0",
            "dtype": "bfloat16",
            "attn": "sdpa",  # v4.3.0：Windows 免编译 flash-attn，固定 sdpa
        },
        "kokoro": {
            "python": "",  # 装了 kokoro 的 python.exe（可选；留空自动探测独立 venv / 主 venv）
            "venv": "",  # 独立 Kokoro 环境目录（可选，如 E:\\muse\\kokoro-venv；环境变量 LOWVRAM_KOKORO_VENV 可覆盖）
            "model_dir": "",  # Kokoro 模型目录（可选，如 E:\\muse\\kokoro-model；环境变量 LOWVRAM_KOKORO_MODEL_DIR 可覆盖）
            "voice": "zf_xiaoxiao",
            "speed": 1.0,
            "lang": "z",
            "repo": "hexgrad/Kokoro-82M-v1.1-zh",
            "engine": "auto",
            "model": "",
            "voices": "",
        },
        "custom_tts_cmd": "",  # 占位符 {text} {text_file} {out} {voice} {lang} {speed}
        "ace_step": {
            "python": "",
            "root": "",
            "config_path": "acestep-v15-turbo",
            "lm_model": "acestep-5Hz-lm-0.6B",
            "backend": "auto",
            "device": "cuda",
            "offload": "auto",
        },
        "music_library": "",
    },
    "matting": {
        "rembg_python": "",
        "rembg_model": "u2net",  # 永远不要用默认 bria-rmbg（商用需付费协议）
        "sam3_model": "sam3.1_multiplex_fp16.safetensors",
    },
    "grid": {
        "max_cells": 60,
    },
    "post": {
        "auto_loudnorm": True,
        "gif_width": 480,
        "gif_fps": 12,
    },
    "ui": {
        "mode": "novice",  # novice / advanced
        "wizard_done": False,
    },
    "setup": {
        "last_checked_at": 0,
        "last_result": {},
    },
    # ---- v4.0.0 新增 ----
    "wildcards": {
        "dir": "",  # 自定义通配符 .txt 词库目录（留空 = 数据目录/wildcards）
        "default_mode": "off",  # off / random / sequential / cartesian
        "max_results": 128,
    },
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """读写 config.local.json。构造时可传 config_path 便于测试。"""

    def __init__(self, config_path: str | os.PathLike | None = None, work_root: str | None = None):
        if config_path is None:
            env_cfg = os.environ.get("LOWVRAM_STUDIO_CONFIG")
            if env_cfg:
                config_path = env_cfg
            else:
                wr = work_root or default_work_root()
                config_path = str(Path(wr) / "config.local.json")
        self.path = Path(config_path)
        self.work_root = work_root or default_work_root()
        self.data: dict = {}
        self.load()

    # ---------- 读写 ----------
    def load(self) -> dict:
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["work_root"] = self.work_root
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    if loaded.get("work_root"):
                        self.work_root = loaded["work_root"]
                        cfg["work_root"] = self.work_root
                    cfg = deep_merge(cfg, loaded)
            except Exception:
                # 配置文件坏了：备份一份，不覆盖原文件
                try:
                    bak = self.path.with_suffix(self.path.suffix + ".broken.bak")
                    if not bak.exists():
                        bak.write_bytes(self.path.read_bytes())
                except Exception:
                    pass
        cfg = _fill_dynamic_defaults(cfg)
        self.data = cfg
        return self.data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except Exception:
            pass

    # ---------- 访问 ----------
    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.data
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self.data
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def update(self, patch: dict) -> dict:
        """深合并更新；忽略被掩码的密钥占位符。"""
        clean = _strip_masked_secrets(patch)
        # 不允许外部改这些字段
        for forbidden in ("version",):
            clean.pop(forbidden, None)
        self.data = deep_merge(self.data, clean)
        self.data = _fill_dynamic_defaults(self.data)
        self.save()
        return self.data

    def public_dict(self) -> dict:
        """返回给前端/日志的配置：密钥打码。"""
        from .security import mask_secret

        pub = copy.deepcopy(self.data)
        net = pub.get("network", {})
        for k in SECRET_KEYS:
            if k in net:
                net[k] = mask_secret(net.get(k, ""))
                net[k + "_set"] = bool(self.get(f"network.{k}", ""))
        lan = pub.get("lan", {})
        lan["password_hash"] = "***" if lan.get("password_hash") else ""
        lan["password_salt"] = "***" if lan.get("password_salt") else ""
        lan["password_set"] = bool(self.get("lan.password_hash"))
        br = pub.get("bridge", {})
        raw_tok = self.get("bridge.token", "")
        br["token"] = mask_secret(raw_tok) if raw_tok else ""
        br["token_set"] = bool(raw_tok)
        br["token_masked"] = mask_secret(raw_tok) if raw_tok else ""
        # 实验性开关只是配置占位，永远不保证可用
        return pub

    # ---------- 路径助手 ----------
    @property
    def output_dir(self) -> Path:
        return Path(self.get("paths.output_dir"))

    @property
    def data_dir(self) -> Path:
        p = Path(self.get("paths.data_dir"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def temp_dir(self) -> Path:
        p = Path(self.get("paths.temp_dir"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def backup_dir(self) -> Path:
        p = Path(self.get("paths.backup_dir"))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def cache_root(self) -> Path:
        return Path(self.get("paths.cache_root"))

    @property
    def hf_endpoint(self) -> str:
        if self.get("network.use_hf_mirror", True):
            return str(self.get("network.hf_mirror")).rstrip("/")
        return str(self.get("network.hf_official")).rstrip("/")

    def comfy_models_dir(self) -> Path:
        explicit = self.get("paths.comfy_models_dir")
        if explicit:
            return Path(explicit)
        comfy = self.get("comfyui.path")
        if comfy:
            return Path(comfy) / "models"
        return Path(self.get("paths.models_root"))

    def cache_env_mapping(self) -> dict[str, str]:
        """子进程/缓存环境变量（不建目录、不读 os.environ）：全部指向纯 ASCII 路径（v4.3.0）。"""
        cache = Path(ascii_cache_path(self.cache_root, "cache"))
        temp = Path(ascii_cache_path(self.temp_dir, "temp"))
        return {
            "HF_HOME": str(cache / "huggingface"),
            "HUGGINGFACE_HUB_CACHE": str(cache / "huggingface" / "hub"),
            "PIP_CACHE_DIR": str(cache / "pip"),
            "UV_CACHE_DIR": str(cache / "uv"),
            "TORCH_HOME": str(cache / "torch"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
            "GRADIO_TEMP_DIR": str(temp / "gradio"),
            "XDG_CACHE_HOME": str(cache),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
            "npm_config_cache": str(cache / "npm"),
            "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
            "TEMP": str(temp),
            "TMP": str(temp),
            "TMPDIR": str(temp),
        }

    def subprocess_env(self, base: dict | None = None) -> dict:
        """子进程/缓存环境变量：全部指向非 C 盘目录（HF_HOME、PIP_CACHE_DIR、TEMP 等）。

        v4.1.0：缓存/临时目录含中文等非 ASCII 字符时，统一改派到纯英文路径
        （如 ``E:\\lowvram-studio\\cache\\triton``）。真机根因：triton 的 knobs.py 用 UTF-8 读取
        ``TRITON_CACHE_DIR``，经 GBK 传递的中文路径会抛 ``UnicodeDecodeError``（19 分钟后崩溃）。

        v4.3.0（2026-12-30 真机 SSH 会话编码）：TRITON_CACHE_DIR 指向中文路径时 SSH 会话编码会把
        WanGP 整个弄挂（实测 ``E:\\muse\\triton-cache`` 正常）→ 额外补上 TORCH_EXTENSIONS_DIR /
        CUDA_CACHE_PATH，并在写进 env 前逐个再校验一遍必须纯 ASCII。
        """
        env = dict(os.environ if base is None else base)
        mapping = self.cache_env_mapping()
        for k, v_str in mapping.items():
            if not v_str.isascii():
                v_str = ascii_cache_path(v_str, "temp" if k in TEMP_ENV_KEYS else "cache")
            # 在非 Windows 平台（测试/沙箱）遇到 "E:\\..." 这类盘符路径时不要真的去建目录
            if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", v_str):
                env[k] = v_str
                continue
            Path(v_str).mkdir(parents=True, exist_ok=True)
            env[k] = v_str
        # HF_ENDPOINT 是 URL，不是目录：绝不能拿它去 mkdir（v2.0.0 会因此生成 "https:/hf-mirror.com" 垃圾目录）
        env["HF_ENDPOINT"] = str(self.hf_endpoint)
        env["UV_LINK_MODE"] = "copy"
        return env


def ascii_cache_path(path: str | os.PathLike | None, kind: str = "cache") -> str:
    """把可能含中文/空格的缓存目录换成纯 ASCII 路径（v4.1.0，v4.3.0 加强空路径/兜底）。

    - 原路径本身是纯 ASCII：原样返回（零改动）。
    - Windows 盘符路径（``E:\\低显存AI工作台\\缓存``）：派生成 ``E:\\lowvram-studio\\cache``。
    - POSIX 路径：取最长的纯 ASCII 前缀再拼 ``lowvram-studio/<kind>``，保证仍在原来可写的
      目录树里（沙箱测试时也仍位于 tmp_path 下）。
    - 空路径 / 连系统临时目录也含非 ASCII：退到 ``\lowvram-studio\<kind>`` 纯英文兜底。
    返回字符串（而不是 Path），避免在非 Windows 测试机上把 ``E:\\...`` 当成相对目录。
    """
    s = str(path or "").strip()
    if s and s.isascii():
        return s
    m = re.match(r"^([A-Za-z]:)[\\/]", s) if s else None
    if m:
        return f"{m.group(1)}\\lowvram-studio\\{kind}"
    if not s:
        t = str(Path(tempfile.gettempdir()) / "lowvram-studio" / kind)
        if t.isascii():
            return t
        return f"/tmp/lowvram-studio/{kind}" if os.name != "nt" else f"C:\\lowvram-studio\\{kind}"
    p = Path(s)
    parts: list[str] = []
    for part in p.parts:
        if part.isascii():
            parts.append(part)
        else:
            break
    base = Path(*parts) if parts else Path(tempfile.gettempdir())
    out = str(base / "lowvram-studio" / kind)
    if out.isascii():
        return out
    return f"/tmp/lowvram-studio/{kind}" if os.name != "nt" else f"C:\\lowvram-studio\\{kind}"


def _strip_masked_secrets(patch: dict) -> dict:
    """前端回传的掩码值（含 *** 或 已隐藏）不覆盖真密钥。"""
    out = copy.deepcopy(patch or {})
    net = out.get("network")
    if isinstance(net, dict):
        for k in SECRET_KEYS:
            v = net.get(k)
            if isinstance(v, str) and ("***" in v or "已隐藏" in v):
                net.pop(k, None)
            net.pop(k + "_set", None)
    lan = out.get("lan")
    if isinstance(lan, dict):
        for k in ("password_hash", "password_salt", "password_set"):
            lan.pop(k, None)
    br = out.get("bridge")
    if isinstance(br, dict):
        tok = br.get("token")
        if isinstance(tok, str) and (not tok or "***" in tok or "已隐藏" in tok):
            br.pop("token", None)
        br.pop("token_set", None)
        br.pop("token_masked", None)
    return out
