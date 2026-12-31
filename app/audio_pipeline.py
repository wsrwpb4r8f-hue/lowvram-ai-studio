"""有声成片引擎（v3.0.0）—— 配音（TTS）+ 配乐（BGM）+ 精确对齐字幕 + 音视频合成。

设计原则（与 v2.0.0 的「不半成品、不造假」一脉相承）：

1. **可插拔 TTS 注册表**：GPU 侧的 Qwen3-TTS、CPU 侧的 Kokoro-82M、以及通用「外部命令」；
2. **可插拔 BGM 适配器**：ACE-Step 1.5（GPU，串行）+ 本地音频库（混音已有文件）；
3. **严格走 `gpu_mutex` 串行**：音频模型与 ComfyUI / WanGP 绝不共存——生成前 `acquire("audio")`
   （会 `/free` ComfyUI、停掉 WanGP 并等空闲显存），跑完 `finally: release("audio")`；
4. **没装模型就诚实降级**：返回 `ok=False, degraded=True` + 中文原因 + 三步怎么装，
   **绝不生成假音频、绝不把静音当配音**；字幕 `.srt` 仍按镜头时长照写；
5. **时长一律 ffprobe 实测**：每段配音实测时长 → 用 `adelay` 精确放到镜头起点
   （与 `storyboard.timeline()` 的 xfade 重叠口径一致）→ `.srt` 用实测时长，
   不是「按字数估」；
6. **ffmpeg 真合成 + loudnorm**：`loudnorm=I=-16:TP=-1.5:LRA=11`（EBU R128 常用口径），
   沙盒里用真实 ffmpeg 9.0 端到端跑过（见 tests/test_audio_pipeline.py）。

未验证边界：Qwen3-TTS / Kokoro / ACE-Step 的真实权重推理（沙盒无 GPU、无权重），
以及本机 ComfyUI / WanGP 与音频模型的切换时序，均标「未验证，等本机实测」。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import storyboard
from .v43_presets import (
    KOKORO_V1_1_ZH_MODEL_DIR,
    KOKORO_V1_1_ZH_VENV,
    QWEN3_TTS_17B_LOAD_PARAMS,
    QWEN3_TTS_17B_MODEL,
    QWEN3_TTS_CHINESE_VOICES,
    instruct_supported_by,
)
from .media_tools import (
    command_to_text,
    find_ffmpeg,
    find_ffprobe,
    probe_media,
    run_cmd,
)

SCHEMA = "lowvram-audio/3.0"
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"
TTS_NATIVE_SAMPLE_RATE = 24000  # Qwen3-TTS / Kokoro 原生 24kHz 单声道
MIX_SAMPLE_RATE = 48000  # 与 ffmpeg 混音统一升采样至 48kHz
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"}

# v4.3.0：Qwen3-TTS 1.7B-CustomVoice 内置 5 位原生中文音色（单点来源 app/v43_presets.py）
QWEN_SPEAKERS = [dict(v) for v in QWEN3_TTS_CHINESE_VOICES]
# 旧版 0.6B 也支持的非中文音色（仅兼容历史配置，默认模型已改为 1.7B-CustomVoice）
QWEN_OTHER_SPEAKERS = [
    {"id": "Ryan", "label": "Ryan · 节奏感强的男声（英文）"},
    {"id": "Aiden", "label": "Aiden · 阳光美式男声（英文）"},
    {"id": "Ono_Anna", "label": "Ono_Anna · 轻快日语女声（日文）"},
    {"id": "Sohee", "label": "Sohee · 温暖韩语女声（韩文）"},
]

# Kokoro v1.1-zh 常见中文音色（社区工程整理的音色名；未验证，等本机实测）
KOKORO_VOICES = [
    {"id": "zf_xiaoxiao", "label": "zf_xiaoxiao · 中文女声（推荐默认）"},
    {"id": "zf_xiaobei", "label": "zf_xiaobei · 中文女声"},
    {"id": "zf_xiaoni", "label": "zf_xiaoni · 中文女声"},
    {"id": "zf_xiaoyi", "label": "zf_xiaoyi · 中文女声"},
    {"id": "zm_yunjian", "label": "zm_yunjian · 中文男声"},
    {"id": "zm_yunxi", "label": "zm_yunxi · 中文男声"},
    {"id": "zm_yunxia", "label": "zm_yunxia · 中文男声"},
    {"id": "zm_yunyang", "label": "zm_yunyang · 中文男声"},
]

TTS_SPECS = {
    "qwen3_tts": {
        "name": "Qwen3-TTS 1.7B-CustomVoice（本地 GPU）",
        "kind": "gpu",
        "license": "Apache-2.0",
        "vram": "CustomVoice 0.6B ≈ 2.8GB / 1.7B ≈ 3.8GB；Base 克隆 0.6B ≈ 5.6GB、1.7B ≈ 7.5GB（Windows 8GB 固定 bfloat16 + sdpa，免编译 flash-attn）",
        "clone": True,
        "voices": QWEN_SPEAKERS,
        "extra_voices": QWEN_OTHER_SPEAKERS,
        "model_default": QWEN3_TTS_17B_MODEL,
        "load_params": dict(QWEN3_TTS_17B_LOAD_PARAMS),
        "instruct_supported": True,
        "instruct_note": "只有 1.7B 支持 instruct 情绪指令；0.6B 会忽略 instruct。",
        "native_sample_rate": TTS_NATIVE_SAMPLE_RATE,
        "mix_sample_rate": MIX_SAMPLE_RATE,
        "loudnorm": LOUDNORM,
        "serial": "必须走现有 GpuMutex（task=audio）与生图/生视频严格串行，杜绝 8GB OOM",
        "doc": "https://github.com/QwenLM/Qwen3-TTS",
    },
    "kokoro_onnx": {
        "name": "Kokoro-82M（CPU，零显存）",
        "kind": "cpu",
        "license": "模型 Apache-2.0 / kokoro-onnx 代码 MIT",
        "vram": "纯 CPU：fp32 ~300MB、int8 ~110MB，常驻内存数百 MB",
        "clone": False,
        "voices": KOKORO_VOICES,
        "doc": "https://github.com/thewh1teagle/kokoro-onnx",
    },
    "custom_command": {
        "name": "外部命令 TTS（你自己的 CLI）",
        "kind": "external",
        "license": "取决于你的命令",
        "vram": "取决于你的命令",
        "clone": False,
        "voices": [],
        "doc": "",
    },
}

MUSIC_SPECS = {
    "ace_step_1_5": {
        "name": "ACE-Step 1.5（本地 GPU 音乐）",
        "kind": "gpu",
        "license": "MIT（代码与权重）",
        "vram": "≥4GB 仅 DiT；6–8GB 档 = 2B turbo + INT8 + CPU offload（LM 可选 0.6B，后端 pt）；XL(4B) 需 ≥12GB",
        "doc": "https://github.com/ACE-Music/ACE-Step-1.5",
    },
    "local_library": {
        "name": "本地音频库（混音已有 BGM）",
        "kind": "local",
        "license": "取决于你自备的音频",
        "vram": "不占显存",
        "doc": "",
    },
}


def _safe(name: str, limit: int = 40) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", str(name or "")).strip("_")
    return (s[:limit] or "audio")


def _script_path(name: str) -> Path:
    return Path(__file__).resolve().parent.parent / "scripts" / name


# ---------- Kokoro 独立环境探测（快速、只读，绝不 import torch/kokoro） ----------
KOKORO_ENV_PYTHON = ("LOWVRAM_KOKORO_PYTHON", "KOKORO_PYTHON")
KOKORO_ENV_VENV = ("LOWVRAM_KOKORO_VENV", "KOKORO_VENV")
KOKORO_ENV_MODEL_DIR = ("LOWVRAM_KOKORO_MODEL_DIR", "KOKORO_MODEL_DIR")
KOKORO_PROBE_TIMEOUT_S = 5.0


def _env_first(keys: tuple[str, ...]) -> str:
    for key in keys:
        val = os.environ.get(key)
        if val and str(val).strip():
            return str(val).strip()
    return ""


def _cfg_text(config, dotted: str, default: str = "") -> str:
    if config is None:
        return default
    try:
        val = config.get(dotted, default)
    except Exception:
        return default
    return default if val is None else str(val).strip()


def _resolve_python_exe(value: str | os.PathLike) -> tuple[Path | None, Path | None]:
    """把「venv 目录」或「python 可执行文件路径」解析成 (python 路径, venv 目录)。"""
    raw = str(value or "").strip().strip('"')
    if not raw:
        return None, None
    p = Path(raw)
    if p.is_file():
        venv_dir = p.parent.parent if p.parent.name.lower() in ("scripts", "bin") else p.parent
        return p, venv_dir
    if not p.is_dir():
        return None, None
    for rel in ("Scripts/python.exe", "Scripts/python", "bin/python", "bin/python3", "python.exe", "python"):
        cand = p / rel
        if cand.is_file():
            return cand, p
    return None, p


def _site_packages_dirs(venv_dir: Path | None) -> list[Path]:
    if not venv_dir:
        return []
    out: list[Path] = []
    direct = venv_dir / "Lib" / "site-packages"
    if direct.is_dir():
        out.append(direct)
    for pattern in ("lib/python*/site-packages", "lib64/python*/site-packages", "lib/site-packages", "site-packages"):
        for sp in venv_dir.glob(pattern):
            if sp.is_dir() and sp not in out:
                out.append(sp)
    return out


def _has_kokoro_in_site_packages(venv_dir: Path | None) -> bool:
    """只看 site-packages 里有没有 kokoro 包目录/模块文件，不执行任何代码。"""
    for sp in _site_packages_dirs(venv_dir):
        if (sp / "kokoro").exists() or (sp / "kokoro.py").is_file():
            return True
    return False


def _probe_python_has_kokoro(python_exe: Path, timeout: float = KOKORO_PROBE_TIMEOUT_S) -> bool:
    """轻量 find_spec 探测（不 import kokoro/torch），带短超时；失败一律当未检测到。"""
    try:
        res = subprocess.run(
            [str(python_exe), "-c", "import importlib.util; print(bool(importlib.util.find_spec('kokoro')))"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return res.returncode == 0 and (res.stdout or "").strip().lower().endswith("true")
    except Exception:
        return False


def _current_python_has_kokoro() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("kokoro") is not None
    except Exception:
        return False


def _detect_kokoro_model_dir(config=None, venv_dir: Path | str | None = None) -> str:
    candidates: list[str] = []
    env_md = _env_first(KOKORO_ENV_MODEL_DIR)
    if env_md:
        candidates.append(env_md)
    cfg_md = _cfg_text(config, "audio.kokoro.model_dir") or _cfg_text(config, "audio.kokoro_model_dir")
    if cfg_md:
        candidates.append(cfg_md)
    preset_md = str(KOKORO_V1_1_ZH_MODEL_DIR or "").strip()
    if preset_md:
        candidates.append(preset_md)
    if venv_dir:
        try:
            candidates.append(str(Path(venv_dir).parent / "kokoro-model"))
        except Exception:
            pass
    for cand in candidates:
        try:
            if cand and Path(cand).is_dir():
                return str(Path(cand))
        except OSError:
            continue
    return ""


def detect_kokoro_environment(config=None) -> dict:
    """探测 Kokoro 配音后端可用的 Python 环境（只读、不加载模型）。

    优先级：环境变量覆盖 → 显式配置（audio.kokoro.python / audio.kokoro.venv）
    → app/v43_presets.py 记录的已知独立 venv → 工作台主 Python/venv。
    返回 source（external_venv / main_venv）、python、venv_path、kokoro_model_dir。
    """
    candidates: list[tuple[str, str, str]] = []  # (source, origin, raw path)
    env_py = _env_first(KOKORO_ENV_PYTHON)
    env_venv = _env_first(KOKORO_ENV_VENV)
    if env_py:
        candidates.append(("external_venv", "env_override", env_py))
    if env_venv:
        candidates.append(("external_venv", "env_override", env_venv))
    cfg_py = _cfg_text(config, "audio.kokoro.python") or _cfg_text(config, "audio.kokoro_python")
    cfg_venv = _cfg_text(config, "audio.kokoro.venv") or _cfg_text(config, "audio.kokoro_venv")
    if cfg_py:
        candidates.append(("external_venv", "explicit_config", cfg_py))
    if cfg_venv:
        candidates.append(("external_venv", "explicit_config", cfg_venv))
    preset_venv = str(KOKORO_V1_1_ZH_VENV or "").strip()
    if preset_venv:
        candidates.append(("external_venv", "preset_venv", preset_venv))

    tried: list[dict] = []
    for source, origin, raw in candidates:
        py_path, venv_dir = _resolve_python_exe(raw)
        if not py_path:
            tried.append({"source": source, "origin": origin, "path": raw, "reason": "找不到 python"})
            continue
        ok = _has_kokoro_in_site_packages(venv_dir)
        if not ok:
            ok = _probe_python_has_kokoro(py_path)
        if ok:
            model_dir = _detect_kokoro_model_dir(config, venv_dir)
            return {
                "available": True,
                "source": source,
                "origin": origin,
                "python": str(py_path),
                "venv_path": str(venv_dir) if venv_dir else "",
                "kokoro_model_dir": model_dir,
                "model_dir_detected": bool(model_dir),
                "reason": "",
            }
        tried.append({"source": source, "origin": origin, "path": raw, "reason": "该环境里没有 kokoro 包"})

    # 工作台主 venv / 当前 Python：只做轻量 find_spec（不 import kokoro/torch）
    main_py = str(sys.executable or "").strip()
    if main_py and _current_python_has_kokoro():
        main_path = Path(main_py)
        if sys.prefix and sys.prefix != sys.base_prefix:
            venv_dir = Path(sys.prefix)
        elif main_path.parent.name.lower() in ("scripts", "bin"):
            venv_dir = main_path.parent.parent
        else:
            venv_dir = main_path.parent
        model_dir = _detect_kokoro_model_dir(config, venv_dir)
        return {
            "available": True,
            "source": "main_venv",
            "origin": "main_venv",
            "python": main_py,
            "venv_path": str(venv_dir),
            "kokoro_model_dir": model_dir,
            "model_dir_detected": bool(model_dir),
            "reason": "",
        }
    tried.append({"source": "main_venv", "origin": "main_venv", "path": main_py, "reason": "工作台主 Python 没有 kokoro 包"})

    model_dir = _detect_kokoro_model_dir(config, "")
    return {
        "available": False,
        "source": "",
        "origin": "",
        "python": "",
        "venv_path": "",
        "kokoro_model_dir": model_dir,
        "model_dir_detected": bool(model_dir),
        "reason": "未检测到可用的 Kokoro 环境（已查显式配置、预设独立 venv 与工作台主 venv，均未找到 kokoro 包）",
        "tried": tried,
    }


class AudioRegistry:
    """TTS / BGM 后端的可用性探测与真实调用（全部通过独立子进程）。"""

    def __init__(self, config=None, *, run_fn: Callable | None = None, probe_fn: Callable | None = None):
        self.config = config
        self.run_fn = run_fn
        self.probe_fn = probe_fn
        self.ffprobe = find_ffprobe(config)

    # ---------- 通用 ----------
    def _kokoro_env(self) -> dict:
        return detect_kokoro_environment(self.config)

    def _cfg(self, dotted: str, default: Any = "") -> Any:
        if self.config is None:
            return default
        try:
            val = self.config.get(dotted, default)
        except Exception:
            return default
        return default if val is None else val

    def _python_ok(self, dotted: str) -> tuple[bool, str]:
        p = str(self._cfg(dotted, "") or "").strip()
        if not p:
            return False, f"未设置 {dotted}（指向装好该模型的 python.exe）"
        if Path(p).exists():
            return True, ""
        found = shutil.which(p)
        if found:
            return True, ""
        return False, f"{dotted} 指向的 Python 不存在：{p}"

    def _run(self, cmd: list[str], timeout: float, cwd: str | None = None) -> dict:
        if self.run_fn is not None:
            return run_cmd(cmd, self.run_fn, timeout)
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
            return {"returncode": res.returncode, "stdout": res.stdout or "", "stderr": (res.stderr or "")[-4000:]}
        except FileNotFoundError:
            return {"returncode": -1, "stdout": "", "stderr": "找不到可执行文件"}
        except subprocess.TimeoutExpired:
            return {"returncode": -2, "stdout": "", "stderr": f"超时（{timeout:.0f}s）"}

    @staticmethod
    def _last_json(text: str) -> dict | None:
        for line in reversed((text or "").strip().splitlines()):
            s = line.strip()
            if not (s.startswith("{") and s.endswith("}")):
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    def _probe(self, path: str | Path) -> dict:
        if self.probe_fn is not None:
            return self.probe_fn(path)
        return probe_media(path, ffprobe=self.ffprobe)

    # ---------- 状态 ----------
    def tts_status(self) -> dict:
        items = []
        for bid, spec in TTS_SPECS.items():
            ok, why = False, ""
            if bid == "qwen3_tts":
                ok_py, why_py = self._python_ok("audio.qwen.python")
                model = str(self._cfg("audio.qwen.model", QWEN3_TTS_17B_MODEL) or "")
                ok = ok_py and bool(model)
                why = why_py if not ok_py else ("" if model else "未设置 audio.qwen.model")
            elif bid == "kokoro_onnx":
                det = self._kokoro_env()
                ok = bool(det.get("available"))
                why = "" if ok else str(det.get("reason") or "")
                extra = {
                    "source": det.get("source", ""),
                    "origin": det.get("origin", ""),
                    "python": det.get("python", ""),
                    "venv_path": det.get("venv_path", ""),
                    "kokoro_model_dir": det.get("kokoro_model_dir", ""),
                    "model_dir_detected": bool(det.get("model_dir_detected")),
                }
            elif bid == "custom_command":
                cmd = str(self._cfg("audio.custom_tts_cmd", "") or "").strip()
                ok = bool(cmd)
                why = "" if ok else "未设置 audio.custom_tts_cmd"
            item = {
                "id": bid,
                **spec,
                "available": bool(ok),
                "reason": why,
                "unverified": True,
            }
            if bid == "kokoro_onnx":
                item.update(extra)
            items.append(item)
        return {
            "items": items,
            "available": [i["id"] for i in items if i["available"]],
            "note": "只有列出的后端可用；未安装时工作台不会生成任何音频，只保留纯视频 / 本地 BGM / .srt 字幕。真实权重推理未在本沙盒验证。",
            "schema": SCHEMA,
        }

    def music_status(self) -> dict:
        items = []
        for bid, spec in MUSIC_SPECS.items():
            ok, why = False, ""
            if bid == "ace_step_1_5":
                ok_py, why_py = self._python_ok("audio.acestep.python")
                root = str(self._cfg("audio.acestep.root", "") or "").strip()
                ok = ok_py and bool(root)
                if not ok_py:
                    why = why_py
                elif not root:
                    why = "未设置 audio.acestep.root（ACE-Step 1.5 仓库目录）"
            elif bid == "local_library":
                lib = str(self._cfg("audio.music_library", "") or "").strip()
                ok = bool(lib and Path(lib).is_dir())
                why = "" if ok else "未设置 audio.music_library（放 BGM 文件的目录）"
            items.append({"id": bid, **spec, "available": bool(ok), "reason": why, "unverified": True})
        lib = str(self._cfg("audio.music_library", "") or "").strip()
        files = self.list_library(lib) if lib else []
        return {
            "items": items,
            "available": [i["id"] for i in items if i["available"]],
            "library_dir": lib,
            "library_files": files[:200],
            "library_count": len(files),
            "note": "ACE-Step 1.5 需另建环境（≥4GB 显存，6–8GB 档用 2B turbo+INT8+CPU offload），生成时与生图/生视频串行互斥。",
            "schema": SCHEMA,
        }

    # ---------- 选择 ----------
    def resolve_tts(self, backend: str = "auto") -> str | None:
        st = self.tts_status()
        if backend and backend not in ("auto", ""):
            return backend if backend in st["available"] else None
        for bid in ("qwen3_tts", "kokoro_onnx", "custom_command"):
            if bid in st["available"]:
                return bid
        return None

    def resolve_music(self, source: str = "auto") -> str | None:
        st = self.music_status()
        if source and source not in ("auto", ""):
            return source if source in st["available"] else None
        for bid in ("ace_step_1_5", "local_library"):
            if bid in st["available"]:
                return bid
        return None

    # ---------- 本地音频库 ----------
    def list_library(self, folder: str = "") -> list[dict]:
        folder = folder or str(self._cfg("audio.music_library", "") or "")
        if not folder or not Path(folder).is_dir():
            return []
        out = []
        for p in sorted(Path(folder).rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                out.append({"path": str(p), "name": p.name, "size": p.stat().st_size})
        return out

    def _allowed_bgm_roots(self) -> list[Path]:
        """显式指定的 BGM 只能来自这些目录：本地音频库 + 工作台自己的输出/数据/临时目录。"""
        roots: list[Path] = []
        lib = str(self._cfg("audio.music_library", "") or "").strip()
        if lib:
            roots.append(Path(lib))
        if self.config is not None:
            for dotted in ("paths.output_dir", "paths.data_dir", "paths.temp_dir"):
                v = str(self._cfg(dotted, "") or "").strip()
                if v:
                    roots.append(Path(v))
        return roots

    def pick_from_library(self, keyword: str = "", explicit: str = "") -> dict:
        if explicit:
            p = Path(explicit)
            if not p.is_file():
                return {"ok": False, "error": f"指定的 BGM 文件不存在：{explicit}"}
            ok_inside = False
            for root in self._allowed_bgm_roots():
                try:
                    rp = p.resolve()
                    rr = root.resolve()
                    if rp == rr or rr in rp.parents:
                        ok_inside = True
                        break
                except Exception:
                    continue
            if self._allowed_bgm_roots() and not ok_inside:
                return {"ok": False, "error": "指定的 BGM 必须在本地音频库（audio.music_library）或工作台成品/数据/临时目录内（防任意文件读取）"}
            return {"ok": True, "path": str(p)}
        files = self.list_library()
        if not files:
            lib = str(self._cfg("audio.music_library", "") or "")
            return {
                "ok": False,
                "error": f"本地音频库为空或目录未设置（audio.music_library = {lib or '未设置'}），且 ACE-Step 1.5 不可用",
            }
        kw = (keyword or "").strip().lower()
        if kw:
            hit = [f for f in files if kw in f["name"].lower()]
            if hit:
                return {"ok": True, "path": hit[0]["path"], "matched": "keyword"}
        return {"ok": True, "path": files[0]["path"], "matched": "first"}

    # ---------- TTS 合成 ----------
    async def synthesize(
        self,
        text: str,
        out_path: str | Path,
        *,
        backend: str = "auto",
        voice: str = "",
        language: str = "Chinese",
        instruct: str = "",
        ref_audio: str = "",
        ref_text: str = "",
        speed: float = 1.0,
        timeout: float = 900.0,
    ) -> dict:
        bid = self.resolve_tts(backend)
        if not bid:
            st = self.tts_status()
            return {
                "ok": False,
                "backend": backend or "auto",
                "error": "没有可用的本地配音后端（未安装 Qwen3-TTS / Kokoro，也没配置外部命令）",
                "hints": [f"{i['name']}：{i['reason'] or '不可用'}" for i in st["items"]],
                "degraded": True,
            }
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = out.parent / "_req"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        req_path = tmp_dir / f"{out.stem}_{uuid.uuid4().hex[:6]}.json"
        try:
            if bid == "qwen3_tts":
                python = str(self._cfg("audio.qwen.python", "") or "")
                model = str(self._cfg("audio.qwen.model", QWEN3_TTS_17B_MODEL) or "")
                req_instruct = instruct or str(self._cfg("audio.qwen.instruct", "") or "")
                req = {
                    "model": model,
                    "mode": str(self._cfg("audio.qwen.mode", "") or ""),
                    "text": text,
                    "language": language or "Chinese",
                    "speaker": voice or str(self._cfg("audio.qwen.speaker", "Vivian") or "Vivian"),
                    "instruct": req_instruct,
                    "instruct_supported": instruct_supported_by(model),
                    "ref_audio": ref_audio or str(self._cfg("audio.qwen.ref_audio", "") or ""),
                    "ref_text": ref_text or str(self._cfg("audio.qwen.ref_text", "") or ""),
                    "x_vector_only": bool(self._cfg("audio.qwen.x_vector_only", False)),
                    "device": str(self._cfg("audio.qwen.device", "cuda:0") or "cuda:0"),
                    "dtype": str(self._cfg("audio.qwen.dtype", "bfloat16") or "bfloat16"),
                    "attn": str(self._cfg("audio.qwen.attn", "sdpa") or "sdpa"),
                    "native_sample_rate": TTS_NATIVE_SAMPLE_RATE,
                    "out": str(out),
                }
                req_path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
                cmd = [python, str(_script_path("tts_qwen3.py")), str(req_path)]
            elif bid == "kokoro_onnx":
                det = self._kokoro_env()
                python = str(det.get("python") or self._cfg("audio.kokoro.python", "") or "")
                req = {
                    "text": text,
                    "out": str(out),
                    "voice": voice or str(self._cfg("audio.kokoro.voice", "zf_xiaoxiao") or "zf_xiaoxiao"),
                    "speed": float(speed or self._cfg("audio.kokoro.speed", 1.0) or 1.0),
                    "lang": str(self._cfg("audio.kokoro.lang", "z") or "z"),
                    "repo": str(self._cfg("audio.kokoro.repo", "hexgrad/Kokoro-82M-v1.1-zh") or "hexgrad/Kokoro-82M-v1.1-zh"),
                    "engine": str(self._cfg("audio.kokoro.engine", "auto") or "auto"),
                    "model": str(self._cfg("audio.kokoro.model", "") or ""),
                    "voices": str(self._cfg("audio.kokoro.voices", "") or ""),
                }
                req_path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
                cmd = [python, str(_script_path("tts_kokoro.py")), str(req_path)]
            else:  # custom_command
                tpl = str(self._cfg("audio.custom_tts_cmd", "") or "")
                text_file = tmp_dir / f"{out.stem}_{uuid.uuid4().hex[:6]}.txt"
                text_file.write_text(text, encoding="utf-8")
                mapping = {
                    "{text}": text,
                    "{text_file}": str(text_file),
                    "{out}": str(out),
                    "{voice}": voice,
                    "{lang}": language or "Chinese",
                    "{speed}": str(speed),
                }
                cmd = []
                for tok in _split_cmd(tpl):
                    for k, v in mapping.items():
                        tok = tok.replace(k, v)
                    cmd.append(tok)
                if not cmd:
                    return {"ok": False, "backend": bid, "error": "audio.custom_tts_cmd 为空", "degraded": True}
            res = await asyncio.to_thread(self._run, cmd, timeout)
            payload = self._last_json(res.get("stdout") or "")
            bad = res.get("returncode") != 0
            if payload is not None:
                bad = bad or not payload.get("ok")
            elif bid != "custom_command":
                # 内置脚本约定必须回一行 JSON；外部命令只要退出码 0 + 有音频文件即可
                bad = True
            if bad:
                err = (payload or {}).get("error") or f"退出码 {res.get('returncode')}"
                return {
                    "ok": False,
                    "backend": bid,
                    "error": f"{bid} 合成失败：{err}",
                    "stderr": (res.get("stderr") or "")[-800:],
                    "command": command_to_text(cmd),
                    "degraded": True,
                }
            if not out.exists() or out.stat().st_size < 1024:
                return {"ok": False, "backend": bid, "error": f"{bid} 报告成功但没有生成有效音频文件：{out}", "degraded": True}
            info = await asyncio.to_thread(self._probe, out)
            return {
                "ok": True,
                "backend": bid,
                "path": str(out),
                "duration_s": float(info.get("duration_s") or 0.0),
                "sample_rate": int(info.get("sample_rate") or 0),
                "probe_ok": bool(info.get("ok")),
                "probe_error": info.get("error", ""),
                "command": command_to_text(cmd),
                "unverified": True,
            }
        finally:
            try:
                req_path.unlink()
            except Exception:
                pass

    # ---------- BGM 生成 ----------
    async def generate_music(
        self,
        *,
        out_path: str | Path,
        caption: str,
        source: str = "auto",
        duration_s: float = 30.0,
        lyrics: str = "",
        bpm: int = 0,
        seed: int | None = None,
        keyword: str = "",
        explicit_path: str = "",
        timeout: float = 1800.0,
    ) -> dict:
        bid = self.resolve_music(source)
        if not bid:
            st = self.music_status()
            return {
                "ok": False,
                "source": source or "auto",
                "error": "没有可用的 BGM 来源（ACE-Step 1.5 未安装，本地音频库为空）",
                "hints": [f"{i['name']}：{i['reason'] or '不可用'}" for i in st["items"]],
                "degraded": True,
            }
        if bid == "local_library":
            picked = self.pick_from_library(keyword, explicit_path)
            if not picked.get("ok"):
                return {"ok": False, "source": bid, "error": picked.get("error", "本地音频库不可用"), "degraded": True}
            info = await asyncio.to_thread(self._probe, picked["path"])
            return {
                "ok": True,
                "source": bid,
                "path": picked["path"],
                "duration_s": float(info.get("duration_s") or 0.0),
                "generated": False,
                "note": "使用本地音频库里的现成 BGM（未经生成）",
            }
        python = str(self._cfg("audio.acestep.python", "") or "")
        root = str(self._cfg("audio.acestep.root", "") or "")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        req = {
            "out": str(out),
            "caption": caption,
            "lyrics": lyrics,
            "duration": float(duration_s or 30.0),
            "bpm": int(bpm or 0),
            "seed": seed,
            "config_path": str(self._cfg("audio.acestep.config_path", "acestep-v15-turbo") or "acestep-v15-turbo"),
            "lm_model_path": str(self._cfg("audio.acestep.lm_model", "acestep-5Hz-lm-0.6B") or ""),
            "backend": str(self._cfg("audio.acestep.backend", "auto") or "auto"),
            "device": str(self._cfg("audio.acestep.device", "cuda") or "cuda"),
            "project_root": root,
            "offload": str(self._cfg("audio.acestep.offload", "auto") or "auto"),
        }
        req_path = out.parent / f"{out.stem}.req.json"
        req_path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
        cmd = [python, str(_script_path("music_acestep.py")), str(req_path)]
        res = await asyncio.to_thread(self._run, cmd, timeout, root or None)
        payload = self._last_json(res.get("stdout") or "")
        if res.get("returncode") != 0 or not payload or not payload.get("ok"):
            err = (payload or {}).get("error") or f"退出码 {res.get('returncode')}"
            return {
                "ok": False,
                "source": bid,
                "error": f"ACE-Step 1.5 生成失败：{err}",
                "stderr": (res.get("stderr") or "")[-800:],
                "command": command_to_text(cmd),
                "degraded": True,
            }
        if not out.exists() or out.stat().st_size < 1024:
            return {"ok": False, "source": bid, "error": "ACE-Step 报告成功但没有生成音频文件", "degraded": True}
        info = await asyncio.to_thread(self._probe, out)
        return {
            "ok": True,
            "source": bid,
            "path": str(out),
            "duration_s": float(info.get("duration_s") or 0.0),
            "seed": payload.get("seed"),
            "generated": True,
            "command": command_to_text(cmd),
            "unverified": True,
        }


def _split_cmd(template: str) -> list[str]:
    """把命令模板拆成参数：支持 Windows 反斜杠路径，双引号分组。"""
    t = (template or "").strip()
    if not t:
        return []
    if "\\" in t and "/" not in t:
        # Windows 路径：手写拆分，避免 shlex 吃掉反斜杠
        out, cur, quote = [], "", ""
        for ch in t:
            if quote:
                if ch == quote:
                    quote = ""
                else:
                    cur += ch
            elif ch in ("'", '"'):
                quote = ch
            elif ch.isspace():
                if cur:
                    out.append(cur)
                    cur = ""
            else:
                cur += ch
        if cur:
            out.append(cur)
        return out
    import shlex

    try:
        return shlex.split(t, posix=True)
    except Exception:
        return t.split()


# ============================================================
# 有声成片主流程
# ============================================================
class AudioPipeline:
    def __init__(
        self,
        config=None,
        *,
        mutex=None,
        registry: AudioRegistry | None = None,
        run_fn: Callable | None = None,
        probe_fn: Callable | None = None,
    ):
        self.config = config
        self.mutex = mutex
        self.registry = registry or AudioRegistry(config, run_fn=run_fn, probe_fn=probe_fn)
        self.run_fn = run_fn
        self.probe_fn = probe_fn
        self.ffmpeg = find_ffmpeg(config)
        self.ffprobe = find_ffprobe(config)

    # ---------- 小工具 ----------
    def _data_dir(self) -> Path:
        if self.config is not None:
            try:
                return Path(self.config.data_dir)
            except Exception:
                pass
        return Path.home() / ".lowvram-ai-studio" / "数据"

    def work_dir(self, key: str) -> Path:
        p = self._data_dir() / "audio" / _safe(key)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _probe(self, path) -> dict:
        if self.probe_fn is not None:
            return self.probe_fn(path)
        return probe_media(path, ffprobe=self.ffprobe)

    def _run(self, cmd: list[str], timeout: float = 1800.0) -> dict:
        return run_cmd(cmd, self.run_fn, timeout)

    async def _mutex_acquire(self, notes: list[str]) -> str:
        if self.mutex is None:
            return ""
        try:
            # count=True：同类型（例如两个音频任务）并发时按引用计数，不会提前释放
            got = await self.mutex.acquire("audio", count=True)
        except Exception as exc:
            raise AudioBusy(str(exc)) from exc
        for n in got or []:
            if n:
                notes.append(n)
        return "audio"

    async def _mutex_release(self, token: str) -> None:
        if self.mutex is None or not token:
            return
        try:
            await self.mutex.release(token, count=True)
        except Exception:
            pass

    # ---------- 配音 ----------
    async def voiceover(
        self,
        project: dict,
        *,
        backend: str = "auto",
        voice: str = "",
        language: str = "Chinese",
        instruct: str = "",
        ref_audio: str = "",
        ref_text: str = "",
        speed: float = 1.0,
        overflow: str = "pad",
        out_dir: str | Path | None = None,
        keep_existing: bool = True,
    ) -> dict:
        """按分镜逐镜配音 → 实测时长 → 拼成与视频时间轴对齐的整轨 + 精确 `.srt`。"""
        scenes = [s for s in (project.get("scenes") or [])]
        notes: list[str] = []
        warnings: list[str] = []
        result: dict[str, Any] = {
            "schema": SCHEMA,
            "ok": False,
            "degraded": False,
            "backend": "",
            "scenes": [],
            "voice_path": "",
            "srt_path": "",
            "total_s": 0.0,
            "warnings": warnings,
            "mutex": notes,
            "reason": "",
            "unverified": True,
        }
        if not scenes:
            result.update(reason="工程里还没有镜头")
            return result
        # 时间轴必须按「全部镜头」算：没有台词的镜头也要占时间，否则后面镜头的配音会整体错位
        transition_s = 0.0
        oc = project.get("output") or {}
        if (oc.get("transition") or "fade") != "none":
            transition_s = float(oc.get("transition_duration") or 0.0)
        tl = storyboard.timeline(scenes, transition_s)
        tl_by_scene = {id(sc): tm for sc, tm in zip(scenes, tl)}
        lines = [(s, str(s.get("subtitle") or "").strip()) for s in scenes]
        lines = [(s, t) for s, t in lines if t]
        if not lines:
            result.update(
                reason="分镜里没有台词/字幕文本：请先在每镜填「台词」，再点「配音」（不会凭空生成语音）",
                degraded=True,
            )
            return result
        if not self.ffmpeg:
            result.update(reason="系统未找到 ffmpeg：无法合成音轨（装好 ffmpeg 并在设置里填路径）", degraded=True)
            return result
        bid = self.registry.resolve_tts(backend)
        if not bid:
            st = self.registry.tts_status()
            result.update(
                degraded=True,
                reason="没有可用的本地配音后端，已保留纯视频 / 本地 BGM / .srt 字幕（不会生成假配音）",
                hints=[f"{i['name']}：{i['reason'] or '不可用'}" for i in st["items"]],
                how_to=[
                    "GPU 方案：另建 Python 3.12 环境 pip install -U qwen-tts，在设置里填该环境的 python.exe 与模型（Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice，约 3.8GB 显存；Windows 用 bfloat16 + sdpa，免编译 flash-attn）",
                    "CPU 方案：pip install kokoro soundfile \"misaki[zh]\"，在设置里填该环境的 python.exe（不占显存）",
                    "自备 CLI：在设置里填 audio.custom_tts_cmd，占位符 {text_file} {out} {voice} {lang}",
                ],
            )
            result["srt_path"] = str(self.write_srt(project, [None] * len(scenes), result["srt_path"] or None))
            return result
        result["backend"] = bid
        total_s = max((t["end"] for t in tl), default=0.0)
        wd = Path(out_dir) if out_dir else self.work_dir(project.get("id") or f"proj_{uuid.uuid4().hex[:6]}")
        wd.mkdir(parents=True, exist_ok=True)
        token = ""
        segments: list[dict] = []
        try:
            token = await self._mutex_acquire(notes)
            for idx, (sc, text) in enumerate(lines):
                sid = str(sc.get("id") or f"scene{idx}")
                # 缓存键里带上台词哈希：改了台词就不会误用旧音频
                text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
                out = wd / f"{idx + 1:02d}_{sid}_{text_hash}.wav"
                if keep_existing and out.exists() and out.stat().st_size > 1024:
                    info = await asyncio.to_thread(self._probe, out)
                    synth = {"ok": True, "path": str(out), "duration_s": float(info.get("duration_s") or 0.0), "backend": bid, "cached": True}
                else:
                    synth = await self.registry.synthesize(
                        text,
                        out,
                        backend=bid,
                        voice=voice,
                        language=language,
                        instruct=instruct,
                        ref_audio=ref_audio,
                        ref_text=ref_text,
                        speed=speed,
                    )
                entry = {
                    "scene_id": sid,
                    "index": sc.get("index", idx),
                    "text": text,
                    "audio_path": synth.get("path", "") if synth.get("ok") else "",
                    "audio_duration_s": round(float(synth.get("duration_s") or 0.0), 3),
                    "shot_duration_s": round(float((tl_by_scene.get(id(sc)) or {}).get("duration") or sc.get("duration_s") or 0.0), 3),
                    "timeline_start": round(float((tl_by_scene.get(id(sc)) or {}).get("start") or 0.0), 3),
                    "ok": bool(synth.get("ok")),
                    "error": synth.get("error", ""),
                }
                if not synth.get("ok"):
                    warnings.append(f"镜头 {idx + 1} 配音失败：{synth.get('error', '未知错误')}")
                segments.append(entry)
                if idx == 0 and synth.get("ok"):
                    result["sample_command"] = synth.get("command", "")
            ok_segments = [e for e in segments if e["ok"] and e["audio_path"]]
            if not ok_segments:
                result.update(
                    degraded=True,
                    scenes=segments,
                    reason="所有镜头的配音都失败了（没有生成任何音频），已保留纯视频；请看下面的错误原因",
                )
                result["srt_path"] = str(self.write_srt(project, segments, wd / "字幕.srt"))
                return result
            if len(ok_segments) < len(segments):
                warnings.append(f"{len(segments) - len(ok_segments)} 个镜头没有配到音（对应时间段为静音）")
            # 每段按「自己这一镜」的时间轴起点放：按 entry 里记下的 timeline_start，
            # 不再 zip(segments, tl)（有镜头无台词时 zip 会错位）。
            plan = []
            for entry in segments:
                if not entry["ok"]:
                    continue
                start = float(entry.get("timeline_start") or 0.0)
                shot_dur = float(entry.get("shot_duration_s") or 0.0)
                meas = float(entry["audio_duration_s"])
                if meas <= 0:
                    warnings.append(f"镜头 {entry['index'] + 1} 配音时长测不出来（ffprobe），已跳过")
                    continue
                seg_len = shot_dur if overflow == "pad" else meas
                if overflow == "pad" and meas > shot_dur + 0.05:
                    warnings.append(
                        f"镜头 {entry['index'] + 1} 配音 {meas:.2f}s 超过镜头 {shot_dur:.2f}s，已裁到镜头长度（可在分镜里加长这镜，或把 overflow 改成 overlap）"
                    )
                plan.append({"path": entry["audio_path"], "start": start, "length": round(seg_len, 3), "measured": meas})
            voice_path = wd / "配音整轨.wav"
            build = self.build_voice_track(plan, total_s, voice_path)
            if not build.get("ok"):
                result.update(degraded=False, scenes=segments, reason=build.get("error", "配音整轨合成失败"), command=build.get("command", ""))
                return result
            result.update(ok=True, scenes=segments, voice_path=str(voice_path), total_s=round(total_s, 3), command=build.get("command", ""))
            result["srt_path"] = str(self.write_srt(project, segments, wd / "字幕.srt"))
            return result
        except AudioBusy as exc:
            result.update(degraded=True, reason=str(exc), scenes=segments, mutex=notes)
            return result
        finally:
            await self._mutex_release(token)

    # ---------- 配音整轨（adelay 精确对齐） ----------
    def build_voice_track(self, plan: list[dict], total_s: float, out_path: str | Path) -> dict:
        if not plan:
            return {"ok": False, "error": "没有可用的配音片段"}
        if not self.ffmpeg:
            return {"ok": False, "error": "系统未找到 ffmpeg"}
        total = max(float(total_s), max(p["start"] + p["length"] for p in plan))
        cmd = [self.ffmpeg, "-y", "-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        for p in plan:
            cmd += ["-i", str(p["path"])]
        f = [f"[0:a]atrim=0:{total:.3f},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[base]"]
        labels = ["[base]"]
        for i, p in enumerate(plan, start=1):
            delay_ms = int(round(float(p["start"]) * 1000))
            length = float(p["length"])
            f.append(
                f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
                f"apad=whole_dur={length:.3f},atrim=0:{length:.3f},asetpts=N/SR/TB,adelay={delay_ms}|{delay_ms}[v{i}]"
            )
            labels.append(f"[v{i}]")
        f.append("".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0,alimiter=limit=0.95[aout]")
        cmd += ["-filter_complex", ";".join(f), "-map", "[aout]", "-c:a", "pcm_s16le", "-ar", "48000", str(out_path)]
        res = self._run(cmd, timeout=1800)
        ok = res.get("returncode") == 0 and Path(out_path).exists() and Path(out_path).stat().st_size > 1024
        return {
            "ok": ok,
            "path": str(out_path) if ok else "",
            "command": command_to_text(cmd),
            "error": "" if ok else f"ffmpeg 合成配音整轨失败（退出码 {res.get('returncode')}）：{(res.get('stderr') or '')[-500:]}",
        }

    # ---------- 字幕（用实测时长） ----------
    def write_srt(self, project: dict, segments: list[dict | None] | None, srt_path: str | Path | None) -> Path:
        scenes = project.get("scenes") or []
        oc = project.get("output") or {}
        transition_s = float(oc.get("transition_duration") or 0.0) if (oc.get("transition") or "fade") != "none" else 0.0
        tl = storyboard.timeline(scenes, transition_s)
        by_id = {e["scene_id"]: e for e in (segments or []) if isinstance(e, dict)}
        lines: list[str] = []
        n = 1
        for sc, tm in zip(scenes, tl):
            text = str(sc.get("subtitle") or "").strip()
            if not text:
                continue
            start = max(0.0, float(tm["start"]))
            entry = by_id.get(str(sc.get("id")))
            meas = float((entry or {}).get("audio_duration_s") or 0.0)
            shot_end = float(tm["end"])
            if meas > 0:
                end = min(max(start + 0.4, start + meas), shot_end) if meas <= float(tm["duration"]) + 0.05 else max(start + 0.4, shot_end)
            else:
                end = max(start + 0.5, shot_end - transition_s / 2)
            lines.append(f"{n}\n{storyboard._srt_ts(start)} --> {storyboard._srt_ts(end)}\n{text}\n")
            n += 1
        target = Path(srt_path) if srt_path else self.work_dir(project.get("id") or "project") / "字幕.srt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
        return target

    # ---------- BGM ----------
    async def bgm(
        self,
        *,
        prompt: str = "",
        duration_s: float = 30.0,
        source: str = "auto",
        lyrics: str = "",
        bpm: int = 0,
        seed: int | None = None,
        keyword: str = "",
        path: str = "",
        key: str = "bgm",
    ) -> dict:
        wd = self.work_dir(key)
        out = wd / f"bgm_{time.strftime('%H%M%S')}.wav"
        notes: list[str] = []
        token = ""
        try:
            bid = self.registry.resolve_music(source)
            if bid == "local_library":
                return await self.registry.generate_music(
                    out_path=out, caption=prompt, source=bid, duration_s=duration_s,
                    keyword=keyword, explicit_path=path,
                )
            token = await self._mutex_acquire(notes)
            res = await self.registry.generate_music(
                out_path=out,
                caption=prompt or "calm cinematic underscore, soft strings, gentle pulse",
                source=source,
                duration_s=duration_s,
                lyrics=lyrics,
                bpm=bpm,
                seed=seed,
                keyword=keyword,
                explicit_path=path,
            )
            res["mutex"] = notes
            return res
        except AudioBusy as exc:
            return {"ok": False, "degraded": True, "error": str(exc), "mutex": notes}
        finally:
            await self._mutex_release(token)

    # ---------- 与视频合成（loudnorm） ----------
    def build_mix_command(
        self,
        video_path: str | Path,
        out_path: str | Path,
        *,
        voice_path: str = "",
        bgm_path: str = "",
        bgm_volume: float = 0.25,
        keep_original: bool = False,
        loudnorm: bool = True,
        srt_path: str = "",
        burn_subtitles: bool = False,
        reencode_video: bool = False,
        duration_s: float = 0.0,
        has_original_audio: bool = True,
    ) -> list[str]:
        if not self.ffmpeg:
            raise RuntimeError("系统未找到 ffmpeg")
        cmd = [self.ffmpeg, "-y", "-i", str(video_path)]
        idx = 1
        voice_idx = bgm_idx = None
        if voice_path:
            voice_idx = idx
            cmd += ["-i", str(voice_path)]
            idx += 1
        if bgm_path:
            bgm_idx = idx
            cmd += ["-stream_loop", "-1", "-i", str(bgm_path)]
            idx += 1
        filters: list[str] = []
        audio_inputs: list[str] = []
        have_original_audio = bool(has_original_audio and (keep_original or (voice_idx is None and bgm_idx is None)))
        if have_original_audio:
            filters.append("[0:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a0]")
            audio_inputs.append("[a0]")
        if voice_idx is not None:
            filters.append(f"[{voice_idx}:a]aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[avo]")
            audio_inputs.append("[avo]")
        if bgm_idx is not None:
            trim = f",atrim=0:{duration_s:.3f}" if duration_s else ""
            filters.append(f"[{bgm_idx}:a]aresample=48000,volume={float(bgm_volume):.3f}{trim},aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[abg]")
            audio_inputs.append("[abg]")
        if not audio_inputs:
            raise RuntimeError("没有可用的音频输入（视频本身没有音轨，也没有配音/BGM）")
        if len(audio_inputs) == 1:
            filters.append(f"{audio_inputs[0]}anull[amixed]")
        else:
            filters.append("".join(audio_inputs) + f"amix=inputs={len(audio_inputs)}:duration=first:dropout_transition=0:normalize=0[amixed]")
        last = "[amixed]"
        if loudnorm:
            filters.append(f"[amixed]{LOUDNORM},aresample=48000[anorm]")
            last = "[anorm]"
        filters.append(f"{last}alimiter=limit=0.95[aout]")
        vlabel = "0:v"
        if burn_subtitles and srt_path:
            style = "FontName=Microsoft YaHei,FontSize=18,PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=1"
            filters.append(f"[0:v]subtitles='{storyboard._ff_escape(srt_path)}':force_style='{style}'[vsub]")
            vlabel = "[vsub]"
            reencode_video = True
        cmd += ["-filter_complex", ";".join(filters), "-map", vlabel, "-map", "[aout]"]
        if reencode_video:
            cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
        else:
            cmd += ["-c:v", "copy"]
        cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
        if duration_s:
            cmd += ["-t", f"{duration_s:.3f}"]
        cmd += [str(out_path)]
        return cmd

    def mix(
        self,
        video_path: str | Path,
        out_path: str | Path,
        *,
        voice_path: str = "",
        bgm_path: str = "",
        bgm_volume: float = 0.25,
        keep_original: bool = False,
        loudnorm: bool = True,
        srt_path: str = "",
        burn_subtitles: bool = False,
        reencode_video: bool = False,
        run_fn: Callable | None = None,
    ) -> dict:
        src = Path(video_path)
        out = Path(out_path)
        if not src.is_file():
            return {"ok": False, "error": f"源视频不存在：{src}"}
        if src.resolve() == out.resolve():
            return {"ok": False, "error": "输出路径不能与源文件相同（绝不覆盖源文件）"}
        info = self._probe(src)
        if not info.get("ok"):
            return {"ok": False, "error": f"读不到源视频信息：{info.get('error')}"}
        if not info.get("has_audio") and not voice_path and not bgm_path:
            return {"ok": False, "error": "源视频没有音轨，也没有提供配音或 BGM（无法做响度标准化）"}
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            cmd = self.build_mix_command(
                src,
                out,
                voice_path=voice_path,
                bgm_path=bgm_path,
                bgm_volume=bgm_volume,
                keep_original=keep_original,
                loudnorm=loudnorm,
                srt_path=srt_path,
                burn_subtitles=burn_subtitles,
                reencode_video=reencode_video,
                duration_s=float(info.get("duration_s") or 0.0),
                has_original_audio=bool(info.get("has_audio")),
            )
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc)}
        res = run_cmd(cmd, run_fn or self.run_fn, 3600)
        ok = res.get("returncode") == 0 and out.exists() and out.stat().st_size > 1024
        out_info = self._probe(out) if ok else {}
        return {
            "ok": ok,
            "output_path": str(out) if ok else "",
            "command": command_to_text(cmd),
            "error": "" if ok else f"ffmpeg 合成失败（退出码 {res.get('returncode')}）：{(res.get('stderr') or '')[-800:]}",
            "duration_s": float(out_info.get("duration_s") or 0.0),
            "has_audio": bool(out_info.get("has_audio")),
            "loudnorm": loudnorm,
            "unverified": True,
        }

    # ---------- 一站式：配音 + 可选 BGM + 合成 ----------
    async def produce(
        self,
        project: dict,
        video_path: str | Path,
        *,
        backend: str = "auto",
        voice: str = "",
        language: str = "Chinese",
        instruct: str = "",
        ref_audio: str = "",
        ref_text: str = "",
        bgm_prompt: str = "",
        bgm_source: str = "auto",
        bgm_path: str = "",
        bgm_volume: float = 0.25,
        loudnorm: bool = True,
        keep_original: bool = False,
        out_dir: str | Path | None = None,
    ) -> dict:
        proj_id = str(project.get("id") or "project")
        wd = Path(out_dir) if out_dir else self.work_dir(proj_id)
        wd.mkdir(parents=True, exist_ok=True)
        vo = await self.voiceover(
            project,
            backend=backend,
            voice=voice,
            language=language,
            instruct=instruct,
            ref_audio=ref_audio,
            ref_text=ref_text,
            out_dir=wd,
        )
        result: dict[str, Any] = {"schema": SCHEMA, "voiceover": vo, "bgm": None, "mix": None, "ok": False, "unverified": True}
        if not vo.get("ok"):
            result["reason"] = vo.get("reason") or "配音失败"
            return result
        bgm_res = None
        info = self._probe(video_path)
        total = float(info.get("duration_s") or vo.get("total_s") or 0.0)
        if bgm_prompt or bgm_path or bgm_source in ("local_library", "ace_step_1_5"):
            bgm_res = await self.bgm(
                prompt=bgm_prompt,
                duration_s=total or 30.0,
                source=bgm_source,
                path=bgm_path,
                key=f"{proj_id}_bgm",
            )
            result["bgm"] = bgm_res
        out_video = wd / f"{_safe(project.get('title') or '成片')}_有声.mp4"
        mixed = self.mix(
            video_path,
            out_video,
            voice_path=vo.get("voice_path", ""),
            bgm_path=(bgm_res or {}).get("path", "") if (bgm_res or {}).get("ok") else "",
            bgm_volume=bgm_volume,
            keep_original=keep_original,
            loudnorm=loudnorm,
            srt_path=vo.get("srt_path", ""),
            burn_subtitles=False,
        )
        result["mix"] = mixed
        result["ok"] = bool(mixed.get("ok"))
        if not result["ok"]:
            result["reason"] = mixed.get("error", "合成失败")
        return result


class AudioBusy(RuntimeError):
    """显存互斥等待失败（音频模型不能与 ComfyUI / WanGP 同时加载）。"""
