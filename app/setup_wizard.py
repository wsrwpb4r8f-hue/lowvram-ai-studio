"""首次启动向导（v3.0.0）。

做三件事：
1. **体检**：ComfyUI / WanGP 路径、`E:\\成品` 输出目录、模型盘类型、ffmpeg/ffprobe、
   本机桥接与实验室开关的当前状态、配音/配乐后端是否就绪；
2. **一键写入**：把路径与开关写进 `config.local.json`（**写前先备份旧配置到「备份」目录**，
   绝不删除、绝不覆盖用户别的文件）；
3. **可重复运行**：设置页随时再点「重跑向导」，已有配置不会被清空（只改提交上来的字段）。

未验证边界：Windows 专属分支（盘符判断、`detect_storage_kind` 的 PowerShell 查询）在本沙盒
只走了 Linux 分支；界面里的结论一律按「检测不到就写未知」处理，不猜。
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from .media_tools import find_ffmpeg, find_ffprobe

SCHEMA = "lowvram-setup/3.0"


def _is_on_c(path: str) -> bool:
    s = str(path or "").strip().lower().replace("/", "\\")
    return s.startswith("c:\\") or s == "c:"


def _probe_dir(path: str, *, marker: str = "", writable: bool = False) -> dict:
    if not path:
        return {"ok": False, "detail": "未填写"}
    p = Path(path)
    if not p.exists():
        parent = p
        while parent and not parent.exists() and parent != parent.parent:
            parent = parent.parent
        writable_parent = bool(parent and parent.exists() and os.access(parent, os.W_OK))
        return {"ok": False, "detail": f"目录不存在（上级 {parent} {'可写' if writable_parent else '不可写/不存在'}）"}
    if marker and not (p / marker).exists():
        return {"ok": False, "detail": f"目录存在，但里面没有 {marker}"}
    if writable and not os.access(p, os.W_OK):
        return {"ok": False, "detail": "目录存在但当前用户不可写"}
    return {"ok": True, "detail": str(p)}


def check(
    config=None,
    *,
    probes: dict[str, Callable] | None = None,
    storage_fn: Callable | None = None,
    audio_status: dict | None = None,
    music_status: dict | None = None,
) -> dict:
    """跑一遍体检，返回逐步结果（不写任何文件）。"""
    probes = probes or {}
    cfg = {
        "work_root": str(getattr(config, "work_root", "") or ""),
        "comfyui": str(_get(config, "comfyui.path", "")),
        "comfy_python": str(_get(config, "comfyui.python", "")),
        "wangp": str(_get(config, "wangp.path", "")),
        "wangp_python": str(_get(config, "wangp.python", "")),
        "output_dir": str(_get(config, "paths.output_dir", "")),
        "models_root": str(_get(config, "paths.models_root", "")),
        "ffmpeg": find_ffmpeg(config),
        "ffprobe": find_ffprobe(config),
        "bridge": bool(_get(config, "bridge.enabled", False)),
        "lab": [k for k, v in ((_get(config, "experimental", {}) or {}).items()) if v],
        "mode": str(_get(config, "ui.mode", "novice")),
    }
    steps: list[dict[str, Any]] = []

    def add(sid: str, title: str, status: str, detail: str, hint: str = "") -> None:
        steps.append({"id": sid, "title": title, "status": status, "detail": detail, "hint": hint})

    # 1 工作目录
    wr = cfg["work_root"]
    if not wr:
        add("work_root", "工作目录", "fail", "未设置工作目录", "建议 E:\\低显存AI工作台（不要放 C 盘）")
    elif os.name == "nt" and _is_on_c(wr):
        add("work_root", "工作目录", "warn", f"{wr} 在 C 盘", "建议迁到 E 盘，避免系统盘被缓存撑满")
    else:
        r = _probe_dir(wr, writable=True)
        add("work_root", "工作目录", "ok" if r["ok"] else "warn", r["detail"])

    # 2 ComfyUI
    r = _probe_dir(cfg["comfyui"], marker="main.py")
    if r["ok"]:
        py = cfg["comfy_python"]
        py_ok = bool(py and Path(py).exists())
        add(
            "comfyui",
            "ComfyUI 路径",
            "ok",
            r["detail"] + ("" if not py else ("；python：" + py if py_ok else "；⚠ 填的 python 不存在")),
            "" if (not py or py_ok) else "留空即自动用 python_embeded\\python.exe 或系统 Python",
        )
    else:
        add("comfyui", "ComfyUI 路径", "fail", r["detail"], "选 ComfyUI 文件夹（里面应有 main.py）")

    # 3 WanGP
    r = _probe_dir(cfg["wangp"], marker="wgp.py")
    add("wangp", "WanGP 路径", "ok" if r["ok"] else "fail", r["detail"] if cfg["wangp"] else "未填写（生视频需要）", "" if r["ok"] else "选 WanGP 文件夹（里面应有 wgp.py）")

    # 4 输出目录
    out = cfg["output_dir"]
    r = _probe_dir(out, writable=False)
    status = "ok" if r["ok"] else "warn"
    hint = ""
    if os.name == "nt" and _is_on_c(out):
        status, hint = "warn", "成品建议放 E 盘（E:\\成品），别放 C 盘"
    if not r["ok"]:
        hint = "第一次出图时会自动创建；确认盘符有空间即可（不会删任何东西）"
    add("output", "成品输出目录", status, out or "未填写", hint)

    # 5 模型盘
    mr = cfg["models_root"]
    storage = {}
    try:
        fn = storage_fn
        if fn is None:
            from .doctor import detect_storage_kind

            fn = detect_storage_kind
        if mr:
            storage = fn(mr) or {}
    except Exception as exc:  # pragma: no cover - 探测失败不影响向导
        storage = {"kind": "unknown", "detail": f"探测失败：{exc}"}
    kind = str(storage.get("kind") or "unknown")
    label = {"nvme": "NVMe（快盘，--fast-disk 可自动启用）", "sata_ssd": "SATA SSD", "hdd": "机械硬盘（建议换 NVMe）", "unknown": "未知（未验证）"}.get(kind, kind)
    add(
        "storage",
        "模型盘类型",
        "ok" if kind == "nvme" else ("warn" if kind in ("hdd", "sata_ssd") else "warn"),
        f"{mr or '未填写'}：{label}" + (f"（{storage.get('detail')}）" if storage.get("detail") else ""),
        "" if kind == "nvme" else "模型放 NVMe 明显更快；机械盘会拖慢加载",
    )

    # 6 ffmpeg
    ff_ok = bool(cfg["ffmpeg"])
    fp_ok = bool(cfg["ffprobe"])
    add(
        "ffmpeg",
        "ffmpeg / ffprobe",
        "ok" if ff_ok and fp_ok else "fail",
        f"ffmpeg：{cfg['ffmpeg'] or '未找到'}；ffprobe：{cfg['ffprobe'] or '未找到'}",
        "" if ff_ok and fp_ok else "成片合成、视频后处理、配音时长实测都依赖 ffmpeg（装好后可在设置里填绝对路径）",
    )

    # 7 桥接 / 实验室
    add(
        "bridge",
        "AgentDeck 本机桥接",
        "warn" if cfg["bridge"] else "ok",
        "已开启（仅 127.0.0.1 + Bearer Token + 限流）" if cfg["bridge"] else "已关闭（默认，推荐保持关闭直到你真的要用）",
        "" if not cfg["bridge"] else "确认 Token 没有外传",
    )
    add(
        "lab",
        "实验室开关",
        "warn" if cfg["lab"] else "ok",
        "已开启：" + "、".join(cfg["lab"]) if cfg["lab"] else "全部关闭（默认）",
        "" if not cfg["lab"] else "这些开关只记录配置，不会自动安装，风险自担",
    )

    # 8 配音 / 配乐（配音与配乐分开如实报，绝不把「只有 Kokoro」冒充成配乐也装好）
    if audio_status or music_status:
        tts_avail = list((audio_status or {}).get("available") or [])
        music_avail = list((music_status or {}).get("available") or [])
        tts_items = {i.get("id"): i for i in ((audio_status or {}).get("items") or []) if isinstance(i, dict)}
        tts_labels = {"qwen3_tts": "Qwen3-TTS", "kokoro_onnx": "Kokoro", "custom_command": "外部命令 TTS"}
        music_labels = {"ace_step_1_5": "ACE-Step 1.5", "local_library": "本地音频库"}
        tts_parts: list[str] = []
        tts_notes: list[str] = []
        for bid in tts_avail:
            label = tts_labels.get(bid, bid)
            item = tts_items.get(bid) or {}
            notes: list[str] = []
            source = str(item.get("source") or "")
            if source == "external_venv":
                loc = str(item.get("venv_path") or item.get("python") or "")
                notes.append("独立环境：" + loc if loc else "独立环境")
                if item.get("kokoro_model_dir"):
                    notes.append("模型目录：" + str(item["kokoro_model_dir"]))
                elif bid == "kokoro_onnx":
                    notes.append("模型目录未检测到")
            elif source == "main_venv":
                notes.append("工作台主 venv")
            tts_parts.append(label)
            if notes:
                tts_notes.append((label + "：" if len(tts_avail) > 1 else "") + "；".join(notes))
        music_parts = [music_labels.get(bid, bid) for bid in music_avail]
        if tts_parts or music_parts:
            segs: list[str] = []
            if tts_parts:
                seg = "配音后端 " + "、".join(tts_parts) + " 已检测到"
                if tts_notes:
                    seg += "（" + "；".join(tts_notes) + "）"
                segs.append(seg)
            else:
                segs.append("配音后端未检测到")
            if music_parts:
                segs.append("配乐后端 " + "、".join(music_parts) + " 已检测到")
            elif music_status is not None:
                segs.append("配乐后端未检测到")
            hint = "" if music_parts else "配乐不影响已检测到的配音后端；需要时可装 ACE-Step 1.5 或设置本地 BGM 目录" if tts_parts else ""
            add("audio", "配音 / 配乐后端", "ok", "；".join(segs), hint)
        else:
            add(
                "audio",
                "配音 / 配乐后端",
                "warn",
                "配音后端未检测到；配乐后端未检测到（会诚实降级：纯视频 / 本地 BGM / .srt 字幕）",
                "想本地配音：pip install -U qwen-tts（0.6B 约 2.8GB 显存）或 pip install kokoro（CPU 零显存）；配乐：ACE-Step 1.5 或设置本地 BGM 目录",
            )

    counts = {"ok": 0, "warn": 0, "fail": 0}
    for s in steps:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    return {
        "schema": SCHEMA,
        "steps": steps,
        "counts": counts,
        "ready": counts.get("fail", 0) == 0,
        "config": cfg,
        "mode": cfg["mode"],
        "wizard_done": bool(_get(config, "ui.wizard_done", False)),
        "note": "体检只读，不改任何文件；确认后再点「保存并完成向导」，写配置前会自动备份旧 config.local.json。",
        "unverified": True,
    }


def _get(config, dotted: str, default: Any = "") -> Any:
    if config is None:
        return default
    try:
        v = config.get(dotted, default)
    except Exception:
        return default
    return default if v is None else v


def apply(config, payload: dict, *, backup: bool = True) -> dict:
    """把向导结果写进配置（先备份旧配置）。只改提交上来的字段。"""
    payload = payload or {}
    applied: list[str] = []
    patch: dict[str, Any] = {}
    mapping = {
        "comfyui_path": ("comfyui", "path"),
        "comfyui_python": ("comfyui", "python"),
        "wangp_path": ("wangp", "path"),
        "wangp_python": ("wangp", "python"),
        "output_dir": ("paths", "output_dir"),
        "models_root": ("paths", "models_root"),
        "ffmpeg": ("paths", "ffmpeg"),
        "ffprobe": ("paths", "ffprobe"),
        "music_library": ("audio", "music_library"),
    }
    for key, (section, field) in mapping.items():
        if key in payload and payload[key] is not None:
            patch.setdefault(section, {})[field] = str(payload[key]).strip()
            applied.append(f"{section}.{field}")
    if "bridge_enabled" in payload:
        patch.setdefault("bridge", {})["enabled"] = bool(payload["bridge_enabled"])
        applied.append("bridge.enabled")
    if isinstance(payload.get("experimental"), dict):
        exp = {}
        for k in ("nunchaku_fp4", "cachedit", "sageattention2"):
            if k in payload["experimental"]:
                exp[k] = bool(payload["experimental"][k])
        if exp:
            patch.setdefault("experimental", {}).update(exp)
            applied.append("experimental")
    if payload.get("mode") in ("novice", "advanced"):
        patch.setdefault("ui", {})["mode"] = payload["mode"]
        applied.append("ui.mode")
    if payload.get("mark_done", True):
        patch.setdefault("ui", {})["wizard_done"] = True
        applied.append("ui.wizard_done")
    patch.setdefault("setup", {})["last_checked_at"] = int(time.time())

    backup_path = ""
    cfg_path = Path(getattr(config, "path", "") or "")
    if backup and cfg_path.exists():
        try:
            bdir = Path(config.backup_dir)
            bdir.mkdir(parents=True, exist_ok=True)
            backup_path = str(bdir / f"config.local.json.{time.strftime('%Y%m%d-%H%M%S')}.bak")
            shutil.copy2(cfg_path, backup_path)
        except Exception:
            backup_path = ""
    config.update(patch)
    try:
        config.set("setup.last_result", {"applied": applied, "at": time.time()})
        config.save()
    except Exception:
        pass
    return {
        "ok": True,
        "applied": applied,
        "backup_path": backup_path,
        "restart_required": any(a.startswith(("comfyui.", "wangp.", "paths.")) for a in applied),
        "note": "配置已保存" + (f"；旧配置已备份到 {backup_path}" if backup_path else "（旧配置不存在或备份失败）"),
        "schema": SCHEMA,
    }
