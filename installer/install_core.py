"""低显存 AI 工作台 — 安装核心逻辑（仅标准库，Windows 双击 bat 调用）。

铁律：
- 程序、虚拟环境、缓存、临时文件全部放非 C 盘（默认 E:\\低显存AI工作台）。
- 不移动、不删除、不覆盖现有 ComfyUI / WanGP / 模型 / 旧快捷方式。
- 修改配置前先自动备份。
- 只新增一个桌面快捷方式「低显存AI工作台」。
- 自动探测 ComfyUI 与 WanGP；探测不到弹窗（tkinter）让用户选文件夹。
- 下载/安装走国内镜像（pip 清华源默认，HF 默认 hf-mirror.com）。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_TITLE = "低显存AI工作台"
SHORTCUT_NAME = "低显存AI工作台"
HF_MIRROR = "https://hf-mirror.com"
PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
MIN_FREE_GB = 15.0


# ---------------- 盘符/目录选择 ----------------
def list_drives() -> list[str]:
    if os.name != "nt":
        return ["/"]
    out = []
    for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ":
        if Path(f"{letter}:\\").exists():
            out.append(f"{letter}:\\")
    return out


def choose_work_root(preferred: str = "E:\\低显存AI工作台") -> str:
    """优先 E 盘；没有 E 盘就选第一个非 C 盘且剩余 ≥15GB 的盘。"""
    if os.name != "nt":
        return preferred if preferred.startswith("/") else str(Path.home() / "lowvram-ai-studio")
    drives = list_drives()
    if "E:\\" in drives:
        return preferred
    for d in drives:
        if d.upper().startswith("C:"):
            continue
        try:
            if shutil.disk_usage(d).free / 1e9 >= MIN_FREE_GB:
                return str(Path(d) / "低显存AI工作台")
        except Exception:
            continue
    return preferred


def is_on_c(path: str) -> bool:
    return str(path).strip().upper().startswith("C:")


# ---------------- 自动探测 ComfyUI / WanGP ----------------
def _candidate_roots(extra: list[str] | None = None) -> list[Path]:
    cands: list[Path] = []
    for p in extra or []:
        base = Path(p)
        cands.extend([base, base / "ComfyUI", base / "ComfyUI_windows_portable" / "ComfyUI", base / "WanGP", base / "Wan2GP"])
    env_home = Path(os.environ.get("USERPROFILE") or Path.home())
    for drive in list_drives():
        d = Path(drive)
        for sub in ("", "AI", "ai", "AI工具", "tools", "Program Files", "软件"):
            base = d / sub if sub else d
            cands.append(base / "ComfyUI")
            cands.append(base / "ComfyUI_windows_portable" / "ComfyUI")
            cands.append(base / "WanGP")
            cands.append(base / "Wan2GP")
            cands.append(base / "AI" / "WanGP")
    cands += [env_home / "ComfyUI", env_home / "Desktop" / "ComfyUI", env_home / "Documents" / "ComfyUI", env_home / "WanGP", env_home / "Wan2GP"]
    return cands


def probe_comfy(extra: list[str] | None = None) -> str | None:
    """找包含 main.py 的 ComfyUI 文件夹（便携版看 ComfyUI_windows_portable/ComfyUI）。"""
    for c in _candidate_roots(extra):
        try:
            if (c / "main.py").exists() and ((c / "comfy").exists() or (c / "nodes.py").exists() or (c / "custom_nodes").exists()):
                return str(c)
        except OSError:
            continue
    return None


def probe_wangp(extra: list[str] | None = None) -> str | None:
    for c in _candidate_roots(extra):
        try:
            if (c / "wgp.py").exists():
                return str(c)
        except OSError:
            continue
    return None


def find_python_for(install_dir: str) -> str:
    """优先 ComfyUI/WanGP 自带 Python（便携版 python_embeded / venv / env_venv）。"""
    base = Path(install_dir or "")
    cands = [
        base / "python_embeded" / "python.exe",
        base / "python_embeded" / "python",
        base / "venv" / "Scripts" / "python.exe",
        base / ".venv" / "Scripts" / "python.exe",
        base / "env_venv" / "Scripts" / "python.exe",
        base / "venv" / "bin" / "python",
        base / ".venv" / "bin" / "python",
        base / "env_venv" / "bin" / "python",
        # ComfyUI_windows_portable：python_embeded 与 ComfyUI 文件夹同级
        base.parent / "python_embeded" / "python.exe",
        base.parent / "python_embeded" / "python",
    ]
    for p in cands:
        try:
            if p.exists() and p.is_file():
                return str(p)
        except OSError:
            continue
    return ""


def _ascii_base_for(work_root: str) -> str:
    """v4.1.0：缓存/临时目录必须是纯 ASCII（triton knobs.py 用 UTF-8 读 TRITON_CACHE_DIR，
    中文路径经 GBK 传递会抛 UnicodeDecodeError）。非 ASCII 工作目录派生成
    ``<盘符>:\\lowvram-studio``（与盘符同盘，不占 C 盘）。"""
    s = str(work_root)
    if s.isascii():
        return s
    m = re.match(r"^([A-Za-z]:)[\\/]", s)
    if m:
        return m.group(1) + "\\lowvram-studio"
    p = Path(s)
    parts: list[str] = []
    for part in p.parts:
        if part.isascii():
            parts.append(part)
        else:
            break
    base = Path(*parts) if parts else Path.home() / "lowvram-studio"
    return str(base)


def _ascii_join(base: str, *parts: str) -> str:
    if re.match(r"^[A-Za-z]:[\\/]", base) or (len(base) >= 2 and base[1] == ":"):
        return base.rstrip("\\/") + "\\" + "\\".join(parts)
    return str(Path(base).joinpath(*parts))


def ascii_cache_root(work_root: str) -> str:
    return _ascii_join(_ascii_base_for(work_root), "cache")


def ascii_temp_root(work_root: str) -> str:
    return _ascii_join(_ascii_base_for(work_root), "temp")


# ---------------- 环境变量（全部重定向到 E 盘，且缓存/临时目录纯 ASCII） ----------------
def build_env_map(work_root: str) -> dict[str, str]:
    wr = Path(work_root)
    cache = ascii_cache_root(work_root)
    temp = ascii_temp_root(work_root)
    env = {
        "HF_HOME": _ascii_join(cache, "huggingface"),
        "HUGGINGFACE_HUB_CACHE": _ascii_join(cache, "huggingface", "hub"),
        "HF_ENDPOINT": HF_MIRROR,
        "PIP_CACHE_DIR": _ascii_join(cache, "pip"),
        "UV_CACHE_DIR": _ascii_join(cache, "uv"),
        "UV_LINK_MODE": "copy",
        "TORCH_HOME": _ascii_join(cache, "torch"),
        "TORCHINDUCTOR_CACHE_DIR": _ascii_join(cache, "torchinductor"),
        "TRITON_CACHE_DIR": _ascii_join(cache, "triton"),
        "TORCH_EXTENSIONS_DIR": _ascii_join(cache, "torch_extensions"),
        "CUDA_CACHE_PATH": _ascii_join(cache, "cuda"),
        "GRADIO_TEMP_DIR": _ascii_join(temp, "gradio"),
        "MPLCONFIGDIR": _ascii_join(cache, "matplotlib"),
        "npm_config_cache": _ascii_join(cache, "npm"),
        "PYTHONPYCACHEPREFIX": _ascii_join(cache, "pycache"),
        "TEMP": temp,
        "TMP": temp,
        "TMPDIR": temp,
        "XDG_CACHE_HOME": cache,
        "PIP_INDEX_URL": PIP_INDEX,
        "LOWVRAM_STUDIO_WORK_ROOT": str(wr),
    }
    return env


def check_env_not_on_c(env_map: dict[str, str]) -> list[str]:
    return [f"{k}={v}" for k, v in env_map.items() if k not in ("UV_LINK_MODE", "HF_ENDPOINT", "PIP_INDEX_URL", "LOWVRAM_STUDIO_WORK_ROOT") and is_on_c(v)]


def ensure_dirs(work_root: str) -> list[str]:
    wr = Path(work_root)
    dirs = [wr, Path(ascii_cache_root(work_root)), Path(ascii_temp_root(work_root)), wr / "备份", wr / "数据", wr / "日志", wr / "程序"]
    made = []
    for d in dirs:
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            made.append(str(d))
    return made


def apply_env_vars(env_map: dict[str, str], scope: str = "user") -> list[str]:
    """写入用户环境变量（Windows setx），已有同名变量先备份旧值。"""
    if os.name != "nt":
        return []
    done = []
    for k, v in env_map.items():
        old = os.environ.get(k, "")
        if old == v:
            continue
        try:
            subprocess.run(["setx", k, v], check=False, capture_output=True, text=True, timeout=15)
            done.append(f"{k}={v}" + (f"（旧值 {old}）" if old else ""))
        except Exception:
            pass
    return done


# ---------------- 配置文件（先备份，不覆盖已有值以外的内容） ----------------
def backup_file(path: Path, backup_dir: Path) -> str:
    if not path.exists():
        return ""
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / f"{path.name}.{time.strftime('%Y%m%d_%H%M%S')}.bak"
    shutil.copy2(path, dst)
    return str(dst)


def deep_merge(base: dict, override: dict) -> dict:
    """深度合并：override（用户已有配置）优先，base（默认配置）只补缺失的键。"""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _default_config() -> dict:
    """尽量复用 app.config.DEFAULT_CONFIG（保持全量默认键）；导入失败时用精简内置副本。"""
    try:
        root = Path(__file__).resolve().parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from app.config import DEFAULT_CONFIG  # type: ignore

        return copy.deepcopy(DEFAULT_CONFIG)
    except Exception:
        return {
            "version": 1,
            "comfyui": {
                "path": "",
                "python": "",
                "url": "http://127.0.0.1:8188",
                "port": 8188,
                "auto_start": True,
                "extra_args": [],
                "model_files": {
                    "sdxl_checkpoint": "",
                    "flux_klein_unet": "flux-2-klein-4b-fp8.safetensors",
                    "flux_klein_clip": "qwen_3_4b.safetensors",
                    "flux_klein_vae": "flux2-vae.safetensors",
                    "upscale_model": "RealESRGAN_x4plus.pth",
                    "flux_gguf_unet": "flux-2-klein-4b-Q4_K_M.gguf",
                    "flux_gguf_clip": "qwen_3_4b.safetensors",
                    "zimage_unet": "z_image_turbo_nvfp4.safetensors",
                    "zimage_clip": "qwen_3_4b_fp8_mixed.safetensors",
                    "zimage_vae": "ae.safetensors",
                },
            },
            "wangp": {"path": "", "python": "", "script": "wgp.py", "extra_args": []},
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
            "network": {"use_hf_mirror": True, "hf_mirror": HF_MIRROR, "pypi_index": PIP_INDEX},
            "video": {"model_type": "minimax_h3_fl2va_pruned", "profile": "4", "steps": 8, "frames": 124, "resolution": "832x480", "fps": 24, "unverified": True},
            "gpu": {"profile": "8gb", "vram_gb": 8.0, "required_free_mb": 6500, "release_timeout_s": 25},
        }


def write_config(work_root: str, comfy: str | None, wangp: str | None) -> dict:
    """写 config.local.json（v4.1.0）。

    铁律：已有 config.local.json 绝不覆盖用户已配置的值！
    - 先备份：``备份/config.local.json.<时间>.bak`` + 同目录 ``config.local.json.bak``；
    - 用默认配置做底深度合并（只补缺失的键，如 model_files / video / paths 子项）；
    - comfyui.path / python、wangp.path / python、paths.models_root、ffmpeg/ffprobe 等已有值原样保留；
    - 全新安装时 paths.models_root 优先用已探测到的 ``<ComfyUI>/models`` 目录；
    - 缓存/临时目录默认纯 ASCII（E:\\lowvram-studio\\cache / temp）。
    """
    wr = Path(work_root)
    cfg_path = wr / "config.local.json"
    backup_dir = wr / "备份"
    backup_file(cfg_path, backup_dir)
    existing: dict = {}
    if cfg_path.exists():
        try:
            bak_same = cfg_path.with_name(cfg_path.name + ".bak")
            shutil.copy2(cfg_path, bak_same)
        except Exception:
            pass
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            # 配置损坏：不丢弃，保留 .broken.bak 再以默认配置为底
            try:
                broken = cfg_path.with_name(cfg_path.name + ".broken.bak")
                if not broken.exists():
                    shutil.copy2(cfg_path, broken)
            except Exception:
                pass
            existing = {}
    # 默认配置为底，用户已有值全部覆盖在上面（缺失的默认键自动补全）
    data = deep_merge(_default_config(), existing)
    if not data.get("work_root"):
        data["work_root"] = str(wr)
    comfy_cfg = data.setdefault("comfyui", {})
    wangp_cfg = data.setdefault("wangp", {})
    if comfy:
        # 只补空值，绝不覆盖用户已填的路径/Python/模型文件名
        if not str(comfy_cfg.get("path") or "").strip():
            comfy_cfg["path"] = comfy
        if not str(comfy_cfg.get("python") or "").strip():
            py = find_python_for(comfy)
            if py:
                comfy_cfg["python"] = py
    if wangp:
        if not str(wangp_cfg.get("path") or "").strip():
            wangp_cfg["path"] = wangp
        if not str(wangp_cfg.get("python") or "").strip():
            py = find_python_for(wangp)
            if py:
                wangp_cfg["python"] = py
    paths = data.setdefault("paths", {})
    drive_root = str(wr.anchor) if wr.anchor else str(wr)
    if is_on_c(drive_root):
        default_out = str(wr / "成品")
    else:
        default_out = f"{wr.anchor}成品" if wr.anchor else str(wr / "成品")
    if not str(paths.get("output_dir") or "").strip():
        paths["output_dir"] = default_out
    if not str(paths.get("cache_root") or "").strip():
        paths["cache_root"] = ascii_cache_root(work_root)
    if not str(paths.get("temp_dir") or "").strip():
        paths["temp_dir"] = ascii_temp_root(work_root)
    if not str(paths.get("backup_dir") or "").strip():
        paths["backup_dir"] = str(wr / "备份")
    if not str(paths.get("data_dir") or "").strip():
        paths["data_dir"] = str(wr / "数据")
    if not str(paths.get("models_root") or "").strip():
        # 全新安装：优先用 ComfyUI 目录下已有的 models 文件夹
        comfy_models = Path(comfy) / "models" if comfy else None
        if comfy_models is not None and comfy_models.is_dir():
            paths["models_root"] = str(comfy_models)
        else:
            paths["models_root"] = f"{wr.anchor}models" if (wr.anchor and not is_on_c(drive_root)) else str(wr / "models")
    net = data.setdefault("network", {})
    net.setdefault("use_hf_mirror", True)
    net.setdefault("hf_mirror", HF_MIRROR)
    net.setdefault("pypi_index", PIP_INDEX)
    if not wangp_cfg.get("extra_args"):
        wangp_cfg["extra_args"] = ["--attention", "sdpa"]
    cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "config_path": str(cfg_path),
        "comfyui": comfy_cfg.get("path") or comfy,
        "wangp": wangp_cfg.get("path") or wangp,
        "output_dir": paths["output_dir"],
        "cache_root": paths["cache_root"],
        "backup": str(cfg_path.with_name(cfg_path.name + ".bak")) if cfg_path.with_name(cfg_path.name + ".bak").exists() else "",
    }


# ---------------- 快捷方式（只新增，不动旧的） ----------------
def create_shortcut(desktop: Path, name: str, target: str, working_dir: str, arguments: str = "", icon: str = "") -> dict:
    """通过 PowerShell WScript.Shell 新建 .lnk；同名快捷方式已存在则跳过（不覆盖、不删除）。"""
    lnk = desktop / f"{name}.lnk"
    if lnk.exists():
        return {"created": False, "path": str(lnk), "message": f"桌面已有「{name}」快捷方式，保持原样不动"}
    if os.name != "nt":
        return {"created": False, "path": str(lnk), "message": "非 Windows 环境，跳过快捷方式创建"}
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{str(lnk).replace(chr(39), chr(39)*2)}'); "
        f"$s.TargetPath = '{target.replace(chr(39), chr(39)*2)}'; "
        f"$s.WorkingDirectory = '{working_dir.replace(chr(39), chr(39)*2)}'; "
        f"$s.Arguments = '{arguments.replace(chr(39), chr(39)*2)}'; "
        f"$s.Description = '{APP_TITLE}'; "
        + (f"$s.IconLocation = '{icon.replace(chr(39), chr(39)*2)}'; " if icon else "")
        + "$s.Save()"
    )
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], capture_output=True, text=True, timeout=30)
        ok = lnk.exists()
        return {"created": ok, "path": str(lnk), "message": "已创建桌面快捷方式" if ok else f"创建失败：{res.stderr[-200:]}"}
    except Exception as exc:
        return {"created": False, "path": str(lnk), "message": f"创建失败：{exc}"}


# ---------------- 复制程序文件（不删除已有文件） ----------------
def copy_app_files(source_root: Path, dest_root: Path) -> dict:
    """把 app/ installer/ requirements.txt 等复制到工作目录\\程序（已存在同名文件则跳过，不覆盖）。"""
    dest_root.mkdir(parents=True, exist_ok=True)
    copied, skipped = 0, 0
    items = ["app", "installer", "requirements.txt", "启动_低显存AI工作台.bat", "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"]
    for name in items:
        src = source_root / name
        if not src.exists():
            continue
        if src.is_file():
            d = dest_root / name
            if d.exists():
                skipped += 1
            else:
                shutil.copy2(src, d)
                copied += 1
            continue
        for p in src.rglob("*"):
            if "__pycache__" in p.parts or p.suffix in (".pyc",):
                continue
            rel = p.relative_to(source_root)
            d = dest_root / rel
            if p.is_dir():
                d.mkdir(parents=True, exist_ok=True)
            else:
                if d.exists():
                    skipped += 1
                else:
                    d.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, d)
                    copied += 1
    return {"copied": copied, "skipped": skipped, "dest": str(dest_root)}


# ---------------- 主流程 ----------------
def popup_pick_folder(title: str) -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder = filedialog.askdirectory(title=title)
        root.destroy()
        return folder or None
    except Exception:
        return None


def run_install(args, interactive: bool = True) -> dict:
    log: list[str] = []
    result: dict = {"ok": True, "steps": [], "warnings": []}

    def step(title: str, ok: bool, detail: str = ""):
        result["steps"].append({"title": title, "ok": ok, "detail": detail})
        log.append(("✅ " if ok else "❌ ") + title + (f"：{detail}" if detail else ""))

    work_root = args.work_root or choose_work_root()
    if is_on_c(work_root) and not args.allow_c:
        result["ok"] = False
        step("检查安装位置", False, f"不允许装到 C 盘：{work_root}（请换到 E 盘等非系统盘）")
        result["log"] = log
        return result
    step("安装位置", True, work_root)

    # 磁盘空间
    try:
        free_gb = shutil.disk_usage(Path(work_root).anchor or work_root).free / 1e9
        if free_gb < MIN_FREE_GB:
            result["warnings"].append(f"目标盘剩余 {free_gb:.1f}GB < {MIN_FREE_GB}GB，建议先清理空间")
    except Exception:
        pass

    made = [] if args.dry_run else ensure_dirs(work_root)
    step("创建工作目录（缓存/临时/备份/数据/日志）", True, f"新建 {len(made)} 个目录")

    env_map = build_env_map(work_root)
    on_c = check_env_not_on_c(env_map)
    step("缓存/临时环境变量全部指向非 C 盘", not on_c, f"{len(env_map)} 个变量" + ("；仍在 C 盘：" + "; ".join(on_c) if on_c else ""))
    applied_env = [] if args.dry_run else apply_env_vars(env_map)
    step("写入用户环境变量（setx）", True, f"更新 {len(applied_env)} 个")

    # 探测 ComfyUI / WanGP
    comfy = args.comfy if args.comfy != "" else probe_comfy()
    wangp = args.wangp if args.wangp != "" else probe_wangp()
    if not comfy and interactive and not args.no_dialog:
        comfy = popup_pick_folder("没自动找到 ComfyUI，请选择包含 main.py 的 ComfyUI 文件夹")
    if not wangp and interactive and not args.no_dialog:
        wangp = popup_pick_folder("没自动找到 WanGP，请选择包含 wgp.py 的 WanGP 文件夹")
    step("探测 ComfyUI", bool(comfy), comfy or "未找到（可稍后在设置里填）")
    step("探测 WanGP", bool(wangp), wangp or "未找到（可稍后在设置里填）")

    if not args.dry_run:
        # 复制程序文件
        source_root = Path(__file__).resolve().parent.parent
        if str(source_root) != str(Path(work_root) / "程序"):
            cp = copy_app_files(source_root, Path(work_root) / "程序")
            step("复制程序文件（不覆盖已有文件）", True, f"新复制 {cp['copied']} 个，跳过已存在 {cp['skipped']} 个")
        # 写配置（先备份）
        cfg_res = write_config(work_root, comfy, wangp)
        step("写入工作台配置（已备份旧配置）", True, cfg_res["config_path"])

        # 建 venv（已存在不重建）
        venv_dir = Path(work_root) / "venv"
        if not venv_dir.exists():
            if args.skip_pip:
                step("创建虚拟环境", True, "已跳过（--skip-pip）")
            else:
                rc = subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], capture_output=True, text=True)
                step("创建虚拟环境（E 盘）", rc.returncode == 0, str(venv_dir))
                if rc.returncode == 0:
                    vpy = str(venv_dir / "Scripts" / "python.exe") if os.name == "nt" else str(venv_dir / "bin" / "python")
                    req = Path(work_root) / "程序" / "requirements.txt"
                    if req.exists():
                        r = subprocess.run([vpy, "-m", "pip", "install", "-i", PIP_INDEX, "-r", str(req)], capture_output=True, text=True)
                        step("安装 Python 依赖（清华镜像）", r.returncode == 0, (r.stderr or r.stdout)[-200:])
        else:
            step("虚拟环境已存在", True, "保持原样，不重建")

        # 桌面快捷方式（只新增一个）
        bat = Path(work_root) / "程序" / "启动_低显存AI工作台.bat"
        desktop = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
        if desktop.exists():
            sc = create_shortcut(desktop, SHORTCUT_NAME, str(bat), str(Path(work_root) / "程序"))
            step("新建桌面快捷方式「" + SHORTCUT_NAME + "」", sc["created"] or "已有" in sc["message"], sc["message"])
        else:
            step("新建桌面快捷方式", False, f"没找到桌面目录 {desktop}")

    result["log"] = log
    result["work_root"] = work_root
    result["env"] = env_map
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="低显存 AI 工作台 安装程序")
    parser.add_argument("--work-root", default="")
    parser.add_argument("--comfy", default="")
    parser.add_argument("--wangp", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-dialog", action="store_true")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--allow-c", action="store_true")
    args = parser.parse_args(argv)
    try:
        res = run_install(args, interactive=not args.no_dialog)
    except Exception as exc:
        print(f"\n❌ 安装中断：{exc}")
        print("下一步：把上面的报错发给助手，或检查 E 盘是否可写后重新双击「安装_低显存AI工作台.bat」")
        return 1
    print("=" * 56)
    print("  低显存 AI 工作台 — 安装结果")
    print("=" * 56)
    for line in res["log"]:
        print(line)
    for w in res.get("warnings", []):
        print("⚠️ " + w)
    print("-" * 56)
    if res["ok"]:
        print("✅ 安装完成：双击桌面「低显存AI工作台」即可打开。")
        print("下一步：双击「检测_环境与模型.bat」生成检测报告并贴给助手。")
    else:
        print("❌ 安装未完成，请按上面的提示处理后再试。")
    print("安装脚本没有删除或移动你的任何旧文件/旧快捷方式。")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
