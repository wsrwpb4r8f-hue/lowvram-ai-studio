"""环境医生（只依赖标准库，可被 检测_环境与模型.bat 单独调用）。

检查：Python、NVIDIA 驱动、PyTorch/CUDA（含 RTX 5070 sm_120 内核检查）、依赖、
ComfyUI/WanGP 路径与版本、模型清单与完整性、端口占用、磁盘空间、虚拟内存/页面文件、
路径规范（空格/中文/OneDrive/桌面）与管理员权限、长路径开关、缓存是否落在 C 盘。

一键修复：先列明改动 → 自动备份 → 应用；支持回滚。更新前记录 git commit 作为回滚点。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .wangp_features import detect_wangp_version

MODEL_SUBDIRS = ["checkpoints", "loras", "upscale_models", "diffusion_models", "text_encoders", "vae", "controlnet", "embeddings"]
SAFETENSORS_EXTS = {".safetensors"}
WEIGHT_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft"}


# ---------------- 基础工具 ----------------
def _run(cmd: list[str], timeout: float = 15.0, runner: Callable | None = None, cwd: str | None = None) -> tuple[int, str, str]:
    runner = runner or subprocess.run
    try:
        kw: dict[str, Any] = {"capture_output": True, "text": True, "timeout": timeout}
        if cwd:
            kw["cwd"] = cwd
        res = runner(cmd, **kw)
        return getattr(res, "returncode", 1), getattr(res, "stdout", "") or "", getattr(res, "stderr", "") or ""
    except Exception as exc:
        return -1, "", str(exc)


def disk_info(path: str | Path) -> dict:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        u = shutil.disk_usage(p)
        return {"path": str(p), "total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1), "used_gb": round(u.used / 1e9, 1)}
    except Exception as exc:
        return {"path": str(p), "error": str(exc)}


def is_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def safetensors_info(path: str | Path) -> dict:
    """校验 safetensors 头是否完整：声明大小 == 实际文件大小（可发现截断/未下完）。"""
    p = Path(path)
    try:
        size = p.stat().st_size
        if size < 10:
            return {"ok": False, "error": "文件太小"}
        with open(p, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            if header_len > 200 * 1024 * 1024 or header_len + 8 > size:
                return {"ok": False, "error": "头部长度异常（文件可能损坏）", "size": size}
            header = json.loads(f.read(header_len).decode("utf-8"))
        max_end = 0
        tensor_count = 0
        for k, v in header.items():
            if k == "__metadata__":
                continue
            offs = v.get("data_offsets") if isinstance(v, dict) else None
            if isinstance(offs, list) and len(offs) == 2:
                tensor_count += 1
                max_end = max(max_end, int(offs[1]))
        expected = 8 + header_len + max_end
        return {"ok": expected == size, "tensors": tensor_count, "declared_size": expected, "size": size, "error": "" if expected == size else f"文件大小与头部声明不符（{size} vs {expected}），可能没下完"}
    except Exception as exc:
        return {"ok": False, "error": f"读取失败：{exc}"}


def sha256_file(path: str | Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def find_duplicate_models(roots: list[str | Path], hash_fn: Callable[[Path], str] = sha256_file, min_size: int = 1024 * 1024) -> dict:
    """只读的重复模型扫描：按完整 SHA-256 判重（绝不只看文件名）；只给「建议移动/保留」，不自动删除。"""
    by_size: dict[int, list[Path]] = {}
    for root in roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for p in rp.rglob("*"):
            try:
                if p.is_file() and p.suffix.lower() in WEIGHT_EXTS:
                    s = p.stat().st_size
                    if s >= min_size:
                        by_size.setdefault(s, []).append(p)
            except OSError:
                continue
    groups: list[dict] = []
    hashed: dict[Path, str] = {}
    for size, files in by_size.items():
        if len(files) < 2:
            continue
        by_hash: dict[str, list[Path]] = {}
        for f in files:
            try:
                h = hash_fn(f)
            except Exception:
                continue
            hashed[f] = h
            by_hash.setdefault(h, []).append(f)
        for h, fs in by_hash.items():
            if len(fs) > 1:
                groups.append(
                    {
                        "sha256": h,
                        "size_bytes": size,
                        "files": [str(x) for x in fs],
                        "suggestion": "这些文件内容完全相同（完整 SHA-256 一致）。建议只保留一份在主模型目录，其余可手动移动到备份盘（工作台不会自动删除）。",
                    }
                )
    return {"groups": groups, "scanned_files": sum(len(v) for v in by_size.values()), "hashed_files": len(hashed)}


def scan_models(models_dir: str | Path) -> dict:
    """扫描 ComfyUI models 目录：每类文件清单 + safetensors 完整性。"""
    root = Path(models_dir)
    out: dict[str, Any] = {"models_dir": str(root), "exists": root.exists(), "categories": {}, "total_files": 0}
    if not root.exists():
        return out
    for sub in MODEL_SUBDIRS:
        d = root / sub
        files: list[dict] = []
        if d.exists():
            for p in sorted(d.rglob("*")):
                try:
                    if not (p.is_file() and p.suffix.lower() in WEIGHT_EXTS):
                        continue
                    info: dict[str, Any] = {"name": p.name, "rel": str(p.relative_to(root)), "size_gb": round(p.stat().st_size / 1e9, 3)}
                    if p.suffix.lower() in SAFETENSORS_EXTS:
                        st = safetensors_info(p)
                        info["integrity"] = "ok" if st.get("ok") else "bad"
                        info["integrity_error"] = st.get("error", "")
                    else:
                        info["integrity"] = "pickle（未校验，加载需谨慎）"
                    files.append(info)
                except OSError:
                    continue
        out["categories"][sub] = files
        out["total_files"] += len(files)
    return out


# ---------------- 系统探针（可注入便于测试） ----------------
def _probe_torch(python_exe: str, runner: Callable | None = None) -> dict:
    code = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "    out={'torch': torch.__version__, 'cuda_available': bool(torch.cuda.is_available()), 'cuda_version': torch.version.cuda, "
        "'arch_list': torch.cuda.get_arch_list() if torch.cuda.is_available() else []}\n"
        "    try:\n"
        "        out['gpu_name']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''\n"
        "        out['capability']=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else []\n"
        "    except Exception: pass\n"
        "    print(json.dumps(out))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'error': str(e)}))\n"
    )
    rc, out, err = _run([python_exe, "-c", code], timeout=60, runner=runner)
    line = (out or "").strip().splitlines()[-1] if (out or "").strip() else ""
    try:
        return json.loads(line) if line else {"error": err or f"退出码 {rc}"}
    except Exception:
        return {"error": out[-300:] or err[-300:] or "无法解析 torch 输出"}


def _probe_pagefile() -> dict:
    if os.name != "nt":
        return {"available": False, "note": "非 Windows 系统，跳过页面文件检查"}
    try:
        import ctypes
        from ctypes import wintypes

        class PERFORMANCE_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t), ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t), ("HandleCount", wintypes.DWORD),
                ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD),
            ]

        pi = PERFORMANCE_INFORMATION()
        pi.cb = ctypes.sizeof(pi)
        if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
            mb = 1024 * 1024
            return {
                "available": True,
                "commit_total_mb": round(pi.CommitTotal * pi.PageSize / mb),
                "commit_limit_mb": round(pi.CommitLimit * pi.PageSize / mb),
                "commit_peak_mb": round(pi.CommitPeak * pi.PageSize / mb),
                "physical_total_mb": round(pi.PhysicalTotal * pi.PageSize / mb),
                "physical_available_mb": round(pi.PhysicalAvailable * pi.PageSize / mb),
            }
    except Exception as exc:
        return {"available": False, "note": f"读取失败：{exc}"}
    return {"available": False, "note": "读取失败"}


def _probe_long_paths() -> dict:
    if os.name != "nt":
        return {"available": False, "note": "非 Windows，跳过"}
    try:
        import winreg  # type: ignore

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            val, _ = winreg.QueryValueEx(k, "LongPathsEnabled")
            return {"available": True, "enabled": bool(val)}
    except Exception as exc:
        return {"available": False, "note": str(exc)}


def _probe_admin() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _probe_ram_mb() -> int:
    """物理内存（MB）。优先 psutil，回退 sysconf / ctypes；读不到返回 0。"""
    try:
        import psutil  # type: ignore

        return int(psutil.virtual_memory().total / (1024 * 1024))
    except Exception:
        pass
    try:
        if hasattr(os, "sysconf"):
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 * 1024))
    except Exception:
        pass
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys / (1024 * 1024))
    except Exception:
        pass
    return 0


def parse_linux_disk_kind(dev_name: str, rotational: str) -> str:
    """把 Linux 块设备名 + /sys/block/<base>/queue/rotational 翻成 nvme / hdd / sata_ssd / unknown。"""
    name = (dev_name or "").strip()
    if not name:
        return "unknown"
    if name.startswith("nvme"):
        return "nvme"
    rot = (rotational or "").strip()
    if rot == "1":
        return "hdd"
    if rot == "0":
        return "sata_ssd"
    return "unknown"


def _block_base_name(dev_name: str) -> str:
    """分区名 → 顶层块设备名：nvme0n1p3→nvme0n1，sda1→sda，mmcblk0p1→mmcblk0。"""
    n = (dev_name or "").strip()
    m = re.match(r"^(nvme\d+n\d+)p\d+$", n)
    if m:
        return m.group(1)
    m = re.match(r"^(mmcblk\d+)p\d+$", n)
    if m:
        return m.group(1)
    m = re.match(r"^([a-z]+)\d+$", n)
    if m:
        return m.group(1)
    return n


def detect_storage_kind(path: str | Path, runner: Callable | None = None) -> dict:
    """探测 path 所在存储类型：nvme / sata_ssd / hdd / unknown（尽力而为，失败不报错）。"""
    p = Path(path) if path else Path(".")
    while p and not p.exists() and p != p.parent:
        p = p.parent
    if not p or not p.exists():
        return {"kind": "unknown", "detail": "路径不存在"}
    if os.name == "nt":
        letter = str(p.drive or "")
        if len(letter) >= 2 and letter[1] == ":":
            ps = f"$d=Get-Partition -DriveLetter {letter[0]} -ErrorAction Stop | Get-Disk; Write-Output ($d.BusType + '|' + $d.MediaType)"
            rc, out, err = _run(["powershell", "-NoProfile", "-Command", ps], timeout=15, runner=runner)
            if rc == 0 and "|" in out:
                bus, media = [x.strip().lower() for x in out.strip().splitlines()[-1].split("|", 1)]
                detail = f"BusType={bus}, MediaType={media}"
                if "nvme" in bus:
                    return {"kind": "nvme", "detail": detail}
                if "ssd" in media:
                    return {"kind": "sata_ssd", "detail": detail}
                if "hdd" in media or ("fixed hard disk" in media and "ssd" not in media):
                    return {"kind": "hdd", "detail": detail}
                return {"kind": "unknown", "detail": detail}
            return {"kind": "unknown", "detail": f"PowerShell 查询失败：{(err or out)[-120:]}"}
        return {"kind": "unknown", "detail": "无法判断盘符"}
    # Linux / 开发环境：/proc/self/mountinfo → /sys/dev/block/maj:min/uevent → /sys/class/block/<base>/queue/rotational
    try:
        rp = str(p.resolve())
        st_dev = os.stat(rp).st_dev
        maj, min_ = os.major(st_dev), os.minor(st_dev)
        best = ""
        mi = Path("/proc/self/mountinfo")
        if mi.exists():
            for line in mi.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                mp = parts[4]
                if (rp == mp or rp.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
                    best = mp
                    mm = parts[2].split(":")
                    if len(mm) == 2 and mm[0].isdigit() and mm[1].isdigit():
                        maj, min_ = int(mm[0]), int(mm[1])
        dev_name = ""
        ue = Path(f"/sys/dev/block/{maj}:{min_}/uevent")
        if ue.exists():
            for line in ue.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("DEVNAME="):
                    dev_name = line.split("=", 1)[1].strip()
        if dev_name:
            base = _block_base_name(dev_name)
            rot_file = Path(f"/sys/class/block/{base}/queue/rotational")
            rot = rot_file.read_text(encoding="utf-8", errors="ignore").strip() if rot_file.exists() else ""
            kind = parse_linux_disk_kind(dev_name, rot)
            return {"kind": kind, "detail": f"device={dev_name} base={base} rotational={rot or '?'}"}
        return {"kind": "unknown", "detail": f"dev={maj}:{min_}（未找到块设备信息）"}
    except Exception as exc:
        return {"kind": "unknown", "detail": str(exc)}


def parse_comfy_extra_args(extra_args: list[str] | None) -> dict:
    """解析 ComfyUI 启动额外参数里已废弃/需提醒的项（已核实：--normalvram 在 PR #13922 已移除）。"""
    args = [str(a).strip() for a in (extra_args or []) if str(a).strip()]
    low = [a.lower() for a in args]
    out = {
        "deprecated_normalvram": "--normalvram" in low,
        # v0.47.0（2026-12-01）官方 changelog：新增 --offline / --disable-partner-nodes，--disable-api-nodes 弃用
        "deprecated_disable_api_nodes": "--disable-api-nodes" in low or any(a.startswith("--disable-api-nodes") for a in low),
        "noop_lowvram": "--lowvram" in low,
        "disables_dynamic": [a for a in ("--highvram", "--novram", "--gpu-only", "--cpu") if a in low],
        "async_offload_explicit": [a for a in args if a.lower().startswith("--async-offload")],
        "disable_async_offload": "--disable-async-offload" in low,
        "fast_disk": "--fast-disk" in low,
    }
    return out


def snapshot_pip_freeze(python_exe: str, dest_dir: str | Path, label: str, runner: Callable | None = None) -> dict:
    """更新前/后快照 pip freeze 到备份目录（防升级炸依赖，重点盯 numpy/torch）。"""
    d = Path(dest_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"pip_freeze_{label}.txt"
    rc, out, err = _run([python_exe, "-m", "pip", "freeze"], timeout=60, runner=runner)
    text = out if rc == 0 else f"# snapshot failed: rc={rc} {err[:300]}\n"
    path.write_text(text, encoding="utf-8")
    pkgs = parse_pip_freeze(text)
    return {"ok": rc == 0, "path": str(path), "python": python_exe, "count": len(pkgs), "packages": pkgs, "error": "" if rc == 0 else (err or out)[-200:]}


def parse_pip_freeze(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, _, ver = line.partition("==")
        out[name.strip().lower()] = ver.strip()
    return out


WATCH_PACKAGES = ("numpy", "torch", "torchvision", "torchaudio", "safetensors", "transformers", "onnxruntime", "diffusers")


def diff_pip_freeze(before: dict[str, str], after: dict[str, str], watch: tuple[str, ...] = WATCH_PACKAGES) -> dict:
    """对比前后快照；重点标出 numpy/torch 等关键包的变动（升级后炸依赖多半在这）。"""
    changed: list[dict] = []
    for name in sorted(set(before) | set(after)):
        b, a = before.get(name), after.get(name)
        if b != a:
            changed.append({"package": name, "before": b or "(无)", "after": a or "(无)", "critical": name in watch})
    critical = [c for c in changed if c["critical"] and (c["before"] != "(无)" and c["after"] != "(无)")]
    warnings = [f"关键包变动：{c['package']} {c['before']} → {c['after']}（若更新后报错，回滚到旧版本：pip install {c['package']}=={c['before']}）" for c in critical]
    return {"changed": changed, "warnings": warnings}


def _component_python(config, component: str) -> str:
    if component == "comfyui":
        explicit = config.get("comfyui.python", "")
        base = config.get("comfyui.path", "")
    else:
        explicit = config.get("wangp.python", "")
        base = config.get("wangp.path", "")
    if explicit and Path(explicit).exists():
        return explicit
    if base:
        for rel in ("python_embeded/python.exe", "venv/Scripts/python.exe", ".venv/Scripts/python.exe", "venv/bin/python", ".venv/bin/python"):
            p = Path(base) / rel
            if p.exists():
                return str(p)
    return sys.executable


def _read_git_commit(directory: str | Path) -> str:
    d = Path(directory or "")
    git_path = d / ".git"
    if not git_path.exists():
        return ""
    try:
        if git_path.is_file():
            txt = git_path.read_text(encoding="utf-8").strip()
            if txt.startswith("gitdir:"):
                git_path = (d / txt.split(":", 1)[1].strip()).resolve()
        head = (git_path / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            ref_file = git_path / ref
            if ref_file.exists():
                return ref_file.read_text(encoding="utf-8").strip()[:12]
            packed = git_path / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(ref):
                        return line.split()[0][:12]
            return ""
        return head[:12]
    except Exception:
        return ""


def redact_path(path: str) -> str:
    """诊断包里去掉个人路径：保留盘符，去掉用户名/目录细节。"""
    if not path:
        return path
    s = str(path)
    if re.match(r"^[A-Za-z]:\\", s):
        parts = s.split("\\")
        if len(parts) <= 2:
            return s
        return parts[0] + "\\***\\" + parts[-1]
    s = re.sub(r"(/home/|/Users/)[^/]+", r"\1***", s)
    return s


# ---------------- 检查项 ----------------
def _check(cid: str, name: str, status: str, detail: str, suggestion: str = "", severity: str = "") -> dict:
    if not severity:
        severity = {"ok": "ok", "warn": "warn", "fail": "error"}.get(status, "error")
    return {"id": cid, "name": name, "status": status, "detail": detail, "suggestion": suggestion, "severity": severity}


def run_checks(config, probes: dict | None = None, runner: Callable | None = None) -> list[dict]:
    probes = probes or {}
    checks: list[dict] = []
    is_win = os.name == "nt"

    # 1. Python
    ver = sys.version_info
    if ver >= (3, 10):
        checks.append(_check("python", "Python 版本", "ok", f"{platform.python_version()}（需要 ≥3.10）"))
    else:
        checks.append(_check("python", "Python 版本", "fail", f"{platform.python_version()} 过低", "安装 Python 3.11 或 3.12 到非 C 盘目录"))

    # 2. 系统
    checks.append(_check("platform", "操作系统", "ok" if is_win else "warn", f"{platform.system()} {platform.release()}" + ("" if is_win else "（非 Windows：仅开发/测试环境，GPU 相关项会跳过）")))

    # 3. NVIDIA 驱动
    rc, out, err = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], runner=runner or probes.get("runner"))
    if rc == 0 and out.strip():
        driver_line = out.strip().splitlines()[0]
        parts = [p.strip() for p in driver_line.split(",")]
        driver_ver = parts[1] if len(parts) > 1 else ""
        status = "ok"
        sug = ""
        try:
            dv = float(driver_ver.split(".")[0])
            if dv < 580:
                status, sug = "warn", "驱动 < 580：若要用 CUDA 13 (cu130) 版 PyTorch 需升级 NVIDIA 驱动到 580+；用 cu128 (≥2.7) 则没问题"
        except Exception:
            pass
        checks.append(_check("nvidia_driver", "NVIDIA 显卡与驱动", status, f"{driver_line}（RTX 5070 笔记本 8GB 属 Blackwell sm_120）", sug))
    else:
        checks.append(_check("nvidia_driver", "NVIDIA 显卡与驱动", "warn" if not is_win else "fail", "没有检测到 nvidia-smi 输出", "到 NVIDIA 官网安装最新显卡驱动（RTX 5070 笔记本版）"))

    # 4. PyTorch / CUDA / sm_120
    comfy_py = config.get("comfyui.python", "") if config is not None else ""
    comfy_path = config.get("comfyui.path", "") if config is not None else ""
    if (not comfy_py) and comfy_path:
        for cand in (Path(comfy_path) / "python_embeded" / "python.exe", Path(comfy_path) / "venv" / "Scripts" / "python.exe", Path(comfy_path) / ".venv" / "Scripts" / "python.exe"):
            if cand.exists():
                comfy_py = str(cand)
                break
    python_for_torch = comfy_py or sys.executable
    torch_info_fn = probes.get("torch") or (lambda py: _probe_torch(py, runner))
    tinfo = torch_info_fn(python_for_torch)
    if tinfo and not tinfo.get("error"):
        tv = str(tinfo.get("torch", ""))
        cu = str(tinfo.get("cuda_version") or "")
        arch = tinfo.get("arch_list") or []
        base_detail = f"PyTorch {tv} / CUDA {cu or '无'} / CUDA 可用={tinfo.get('cuda_available')} / GPU={tinfo.get('gpu_name', '')}"
        # RTX 5070 (Blackwell) 需要 sm_120 内核
        capable = tinfo.get("capability") or []
        needs_sm120 = capable == [12, 0] or "5070" in str(tinfo.get("gpu_name", "")) or "50" in str(tinfo.get("gpu_name", ""))[:2]
        if "sm_120" in arch:
            checks.append(_check("torch", "PyTorch / CUDA（ComfyUI 环境）", "ok", base_detail + f"；内核含 sm_120 ✓"))
        elif needs_sm120:
            checks.append(
                _check(
                    "torch", "PyTorch / CUDA（ComfyUI 环境）", "fail",
                    base_detail + "；架构列表缺少 sm_120（RTX 5070 是 Blackwell sm_120）",
                    "必须升级到 PyTorch ≥ 2.7.0 + CUDA 12.8（cu128）或更新（官方现推荐 cu130，需驱动 ≥ 580）。cu124/cu126 不含 sm_120，会报 'sm_120 is not compatible' / 'no kernel image is available'。",
                )
            )
        else:
            checks.append(_check("torch", "PyTorch / CUDA（ComfyUI 环境）", "warn" if not tinfo.get("cuda_available") else "ok", base_detail + f"；arch_list={arch[:6]}", "若用 50 系显卡请确认包含 sm_120；自定义 CUDA attention 报 'Error SM89 Kernel' 时改用 --attention sdpa"))
        try:
            major = float(".".join(tv.split("+")[0].split(".")[:2]))
            if major < 2.7:
                checks.append(_check("torch_version", "PyTorch 版本下限（RTX 5070）", "fail", f"PyTorch {tv} < 2.7.0", "RTX 5070 (sm_120) 至少需要 PyTorch 2.7.0 + CUDA 12.8"))
        except Exception:
            pass
    else:
        checks.append(_check("torch", "PyTorch / CUDA（ComfyUI 环境）", "warn", f"未能读取（{(tinfo or {}).get('error', '未知')}）", "确认 ComfyUI 的 Python 路径设置正确（便携版一般是 python_embeded\\python.exe）"))

    # 5. ComfyUI
    if comfy_path and (Path(comfy_path) / "main.py").exists():
        cver = ""
        for vf in ("comfyui_version.py", "comfyui_version.py"):
            vp = Path(comfy_path) / vf
            if vp.exists():
                m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)", vp.read_text(encoding="utf-8", errors="ignore"))
                if m:
                    cver = m.group(1)
        commit = _read_git_commit(comfy_path)
        checks.append(_check("comfyui", "ComfyUI", "ok", f"路径：{comfy_path}；版本：{cver or '未知'}；git：{commit or '非 git 安装'}"))
    else:
        checks.append(_check("comfyui", "ComfyUI", "fail", "没找到 ComfyUI/main.py", "在「设置」里填写 ComfyUI 文件夹，或运行安装脚本自动探测"))

    # 6. WanGP
    wangp_path = config.get("wangp.path", "") if config is not None else ""
    if wangp_path and (Path(wangp_path) / "wgp.py").exists():
        commit = _read_git_commit(wangp_path)
        checks.append(_check("wangp", "WanGP", "ok", f"路径：{wangp_path}；git：{commit or '非 git 安装'}；生视频走 CLI headless（--process settings.json），不嵌入网页"))
    else:
        checks.append(_check("wangp", "WanGP", "fail", "没找到 WanGP/wgp.py", "在「设置」里填写 WanGP 文件夹，或运行安装脚本自动探测"))

    # 7. 依赖
    missing = []
    for mod in ("fastapi", "uvicorn", "httpx", "psutil"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    try:
        __import__("PIL")
    except Exception:
        missing.append("pillow")
    checks.append(_check("deps", "工作台 Python 依赖", "ok" if not missing else "fail", "全部已安装" if not missing else f"缺少：{', '.join(missing)}", "运行安装脚本（走清华/阿里镜像）或 pip install -r requirements.txt"))

    # 8. 模型清单与完整性
    models_dir = config.comfy_models_dir() if config is not None else ""
    inv = (probes.get("models") or scan_models)(models_dir) if models_dir else {"exists": False, "categories": {}, "total_files": 0}
    bad = [f for fs in inv.get("categories", {}).values() for f in fs if str(f.get("integrity", "")).startswith("bad")]
    total = inv.get("total_files", 0)
    if total > 0:
        status = "warn" if bad else "ok"
        detail = f"目录 {models_dir}：共 {total} 个模型文件" + (f"，其中 {len(bad)} 个 safetensors 完整性异常" if bad else "")
        sug = "异常文件：" + "；".join(f["name"] for f in bad[:5]) + "，建议核对 SHA256 后重下" if bad else ""
    else:
        status, detail, sug = "warn", f"模型目录 {models_dir or '未设置'} 下没扫描到模型文件", "到「模型中心」查看下载清单，或确认 ComfyUI 模型目录设置"
    checks.append(_check("models", "模型清单与完整性", status, detail, sug))

    # 9. 端口
    comfy_port = int(config.get("comfyui.port", 8188)) if config is not None else 8188
    lan_port = int(config.get("lan.port", 8765)) if config is not None else 8765
    port_fn = probes.get("port_open") or is_port_open
    p1 = port_fn("127.0.0.1", comfy_port)
    p2 = port_fn("127.0.0.1", lan_port)
    checks.append(_check("ports", "端口占用", "ok", f"ComfyUI 端口 {comfy_port}：{'已被占用（可能已开着 ComfyUI）' if p1 else '空闲'}；工作台端口 {lan_port}：{'占用' if p2 else '空闲'}"))

    # 10. 磁盘空间
    roots = probes.get("disks") or (["C:\\", "E:\\"] if is_win else ["/", str(config.work_root) if config is not None else "/"])
    d_infos = [disk_info(r) for r in roots]
    low = [d for d in d_infos if d.get("free_gb", 999) < 15]
    checks.append(
        _check("disks", "各盘空间", "warn" if low else "ok", "；".join(f"{d['path']} 剩余 {d.get('free_gb', '?')}GB / 共 {d.get('total_gb', '?')}GB" for d in d_infos), "模型和成品请放剩余空间 ≥15GB 的非 C 盘")
    )

    # 11. 页面文件 / 虚拟内存
    pf = (probes.get("pagefile") or _probe_pagefile)()
    if pf.get("available"):
        avail = pf.get("commit_limit_mb", 0) - pf.get("commit_total_mb", 0)
        status = "ok" if avail > 8000 else "warn"
        checks.append(
            _check(
                "pagefile", "虚拟内存 / 提交上限", status,
                f"物理内存 {round(pf.get('physical_total_mb', 0)/1024)}GB；提交上限 {round(pf.get('commit_limit_mb', 0)/1024)}GB，当前剩余 {round(avail/1024)}GB",
                "生成大模型/视频时若出现 os error 1455（页面文件太小），请把虚拟内存设在 E 盘（建议 16–32GB）。",
            )
        )
    else:
        checks.append(_check("pagefile", "虚拟内存 / 提交上限", "warn", pf.get("note", "无法读取"), "Windows：系统属性 → 高级 → 性能 → 高级 → 虚拟内存，设到 E 盘"))

    # 12. 路径规范 + 管理员
    path_issues = []
    for label, pth in (("ComfyUI", comfy_path), ("WanGP", wangp_path), ("工作目录", config.work_root if config is not None else "")):
        if not pth:
            continue
        if " " in str(pth):
            path_issues.append(f"{label} 路径含空格")
        if re.search(r"[\u4e00-\u9fff]", str(pth)):
            path_issues.append(f"{label} 路径含中文")
        if "OneDrive" in str(pth):
            path_issues.append(f"{label} 在 OneDrive 同步目录（可能被同步锁文件）")
        if "Desktop" in str(pth) or "桌面" in str(pth):
            path_issues.append(f"{label} 在桌面")
    is_admin = (probes.get("admin") if "admin" in probes else _probe_admin())
    if is_admin:
        path_issues.append("当前以管理员身份运行（部分程序写文件有 WinError 5 权限问题）")
    checks.append(_check("paths", "路径规范", "warn" if path_issues else "ok", "；".join(path_issues) if path_issues else "路径无空格/中文/OneDrive 问题", "建议程序与模型放在 E:\\ 下的纯英文短路径；不要放桌面或 OneDrive"))

    # 13. 长路径
    lp = (probes.get("long_paths") or _probe_long_paths)()
    if lp.get("available"):
        checks.append(_check("long_paths", "Windows 长路径支持", "ok" if lp.get("enabled") else "warn", "LongPathsEnabled=" + ("1" if lp.get("enabled") else "0"), "模型路径很长时（Hugging Face 缓存）建议启用 LongPathsEnabled=1（管理员 reg add 或组策略）"))
    else:
        checks.append(_check("long_paths", "Windows 长路径支持", "warn", lp.get("note", "无法读取")))

    # 14. 缓存位置不在 C 盘
    cache_dirs = [config.get("paths.cache_root", "") if config is not None else "", config.get("paths.temp_dir", "") if config is not None else ""]
    on_c = [c for c in cache_dirs if c and str(c).upper().startswith("C:")]
    checks.append(_check("cache_location", "缓存/临时目录不占 C 盘", "fail" if on_c else "ok", ("仍指向 C 盘：" + "；".join(on_c)) if on_c else "缓存、临时文件均指向非 C 盘目录", "把工作目录设到 E 盘后重新运行安装脚本"))

    # 14b. v4.3.0：缓存环境变量必须纯英文（2026-12-30 真机：SSH 会话编码下中文 TRITON_CACHE_DIR 会把 WanGP 弄挂）
    bad_ascii = []
    if config is not None and hasattr(config, "cache_env_mapping"):
        try:
            from .config import non_ascii_cache_vars

            cache_env = config.cache_env_mapping()
            bad_ascii = [f"{k}={cache_env[k]}" for k in non_ascii_cache_vars(cache_env) if k in cache_env]
        except Exception:
            bad_ascii = []
    checks.append(
        _check(
            "cache_env_ascii",
            "缓存环境变量纯英文（TRITON / Inductor / CUDA）",
            "fail" if bad_ascii else "ok",
            ("含非 ASCII：" + "；".join(bad_ascii)) if bad_ascii else "TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / TORCH_EXTENSIONS_DIR / CUDA_CACHE_PATH 均为纯 ASCII",
            "把工作目录/缓存目录改到纯英文路径（如 E:\\lowvram-studio\\cache）；真机实测中文 TRITON_CACHE_DIR 在 SSH 会话编码下会让 WanGP 崩溃，E:\\muse\\triton-cache 正常",
        )
    )

    # 15. HF 镜像与密钥
    net = config.public_dict().get("network", {}) if config is not None else {}
    checks.append(_check("hf_endpoint", "模型下载源", "ok", f"HF 源：{config.hf_endpoint if config is not None else ''}（镜像域名不会发送 HF Token）；pip 源：{net.get('pypi_index', '')}", "Civitai 无可靠官方国内镜像：需要时自填代理与 API Key"))

    # ---- v2.0 新检（第三轮调研 2026-12-30） ----
    # 16. 模型盘存储类型：NVMe vs SATA/HDD（WanGP MMGP v4 利用 NVMe 读速；ComfyUI --fast-disk 自动检测快盘）
    model_root = config.get("paths.models_root", "") if config is not None else ""
    storage_probe = probes.get("storage") or (lambda pth: detect_storage_kind(pth, runner))
    st_info = storage_probe(model_root) if model_root else {"kind": "unknown", "detail": "未设置 paths.models_root"}
    kind = st_info.get("kind", "unknown")
    kind_label = {"nvme": "NVMe 固态", "sata_ssd": "SATA 固态", "hdd": "机械硬盘", "unknown": "未知"}.get(kind, kind)
    if kind == "nvme":
        checks.append(_check("model_storage", "模型盘存储类型（NVMe / SATA / HDD）", "ok", f"模型盘 {model_root}：{kind_label}（{st_info.get('detail', '')}）。NVMe 才能吃到 WanGP MMGP v4 的流式加速与 ComfyUI --fast-disk 自动快盘模式"))
    elif kind == "sata_ssd":
        checks.append(_check("model_storage", "模型盘存储类型（NVMe / SATA / HDD）", "warn", f"模型盘 {model_root}：{kind_label}（{st_info.get('detail', '')}）", "SATA SSD 顺序读约 500MB/s，WanGP 块交换/流式会比 NVMe 慢，且 ComfyUI 的 --fast-disk 自动模式可能不触发；如有可能把模型移到 NVMe 盘；没有 NVMe 就继续用，不会报错"))
    elif kind == "hdd":
        checks.append(_check("model_storage", "模型盘存储类型（NVMe / SATA / HDD）", "warn", f"模型盘 {model_root}：{kind_label}（{st_info.get('detail', '')}）", "机械硬盘做流式加载会非常慢（模型比显存大时需要反复读盘）；强烈建议把模型移到 NVMe 固态"))
    else:
        checks.append(_check("model_storage", "模型盘存储类型（NVMe / SATA / HDD）", "warn", f"模型盘 {model_root or '未设置'}：无法判断存储类型（{st_info.get('detail', '')}）", "可手动查：Windows 任务管理器 → 性能 → 磁盘；NVMe 对 WanGP 流式加载最有利"))

    # 17. ComfyUI 启动参数体检（--normalvram 已移除；--lowvram 开动态显存时无效；互斥开关会关掉动态显存）
    extra = parse_comfy_extra_args(config.get("comfyui.extra_args", []) if config is not None else [])
    problems: list[str] = []
    suggestions: list[str] = []
    if extra["deprecated_normalvram"]:
        problems.append("--normalvram 已在 ComfyUI PR #13922（2026-05-16）移除，新版会直接启动报错")
        suggestions.append("在环境医生勾选「移除已废弃的 --normalvram」自动修复，或手动从设置里删掉")
    if extra["deprecated_disable_api_nodes"]:
        problems.append("--disable-api-nodes 已在 ComfyUI v0.47.0（2026-12-01）起弃用，新版改用 --disable-partner-nodes（或 --offline）")
        suggestions.append("把 --disable-api-nodes 换成 --disable-partner-nodes（只禁用第三方 API 节点）；完全离线用 --offline")
    if extra["noop_lowvram"]:
        problems.append("--lowvram 在开启动态显存（v0.16+ 默认）时是空操作")
        suggestions.append("去掉 --lowvram；爆显存时用 --reserve-vram 1.5（工作台 OOM 重试已自动做）")
    if extra["disables_dynamic"]:
        problems.append("以下参数会关掉动态显存：" + "、".join(extra["disables_dynamic"]))
        suggestions.append("8GB 显存不要用 --highvram/--novram/--gpu-only/--cpu，它们会关闭动态显存导致更易 OOM")
    if problems:
        checks.append(_check("comfy_cli_flags", "ComfyUI 启动参数体检", "fail" if extra["deprecated_normalvram"] else "warn", "；".join(problems), "；".join(suggestions)))
    else:
        checks.append(_check("comfy_cli_flags", "ComfyUI 启动参数体检", "ok", "extra_args 未发现已废弃/无效开关" + ("；已显式配置：" + "、".join(extra["async_offload_explicit"]) if extra["async_offload_explicit"] else "")))

    # 18. 内存与 --async-offload 建议（官方：NVIDIA/AMD 默认已开 2 路）；--fast-disk 快盘提示
    ram_mb = probes["ram_mb"] if "ram_mb" in probes else _probe_ram_mb()
    ram_gb = round(ram_mb / 1024, 1) if ram_mb else 0
    if ram_gb >= 32:
        checks.append(_check("async_offload", "内存与 --async-offload / --fast-disk 建议", "ok", f"物理内存 {ram_gb}GB：充足。ComfyUI 在 NVIDIA/AMD 上默认已开 --async-offload（2 路），无需手加；模型在快盘（NVMe）时会自动启用磁盘后备动态加载（--fast-disk）", "如遇传输相关崩溃可临时加 --disable-async-offload 排查（官方 PR #10953 的建议）"))
    elif ram_gb > 0:
        checks.append(_check("async_offload", "内存与 --async-offload / --fast-disk 建议", "warn", f"物理内存 {ram_gb}GB（<32GB）：--async-offload 默认开着，可能更容易在低内存下触发搬运相关 OOM", "若频繁 OOM 或崩溃，在 ComfyUI 额外参数里加 --disable-async-offload 对比；虚拟内存建议设到 E 盘 16–32GB"))
    else:
        checks.append(_check("async_offload", "内存与 --async-offload / --fast-disk 建议", "warn", "无法读取物理内存", "32GB 内存对 --async-offload（默认开）更舒适；<32GB 如遇崩溃可试 --disable-async-offload"))

    # 19. WanGP 版本与 v20+ 特性可用性（仅提示，不自动启用）
    wv = detect_wangp_version(wangp_path)
    if wv.get("known"):
        vers = wv["version"]
        avail = []
        if not version_ge_local(vers, "18.00"):
            avail.append("低于 v18.00：无 Veda Sparse / Compute Cache")
        if version_ge_local(vers, "20.00"):
            avail.append("Smart Inputs Chunker / VAE Tiling Auto（配置建议）")
        if version_ge_local(vers, "18.21"):
            avail.append("Profile 0（--profile 0）")
        if version_ge_local(vers, "18.19"):
            avail.append("H3 LightVAE INT8")
        if not version_ge_local(vers, "24.10"):
            avail.append("LiveVAE INT8 需 v24.10+")
        checks.append(_check("wangp_version", "WanGP 版本与 8GB 新特性", "ok", f"识别到 WanGP v{vers}（{wv.get('source')}，粗略判断）：" + "；".join(avail), "新特性主要在 WanGP 界面 Configuration 里手动开（工作台会在生视频时附配置建议卡），未验证，等本机实测"))
    else:
        checks.append(_check("wangp_version", "WanGP 版本与 8GB 新特性", "warn", wv.get("note", "未能识别 WanGP 版本"), "在设置里填好 WanGP 文件夹（含 wgp.py）；版本未知时工作台不会启用需新版的功能"))

    return checks


def version_ge_local(current: str, minimum: str) -> bool:
    """本地小封装（避免循环导入）。"""
    from .wangp_features import version_ge

    return version_ge(current, minimum)


# ---------------- 一键修复（先列改动 + 先备份 + 可回滚） ----------------
def plan_fixes(checks: list[dict], config) -> list[dict]:
    """根据检查结果列出可自动修复的项（都不删除任何文件）。"""
    fixes: list[dict] = []
    ids = {c["id"]: c for c in checks}
    if ids.get("deps", {}).get("status") == "fail":
        fixes.append(
            {
                "id": "install_deps",
                "title": "补装工作台 Python 依赖",
                "description": "用国内 pip 源（默认清华）安装 fastapi/uvicorn/httpx/psutil/pillow 到工作台 venv（不碰系统 Python）",
                "changes": ["在工作台 venv 执行 pip install -r requirements.txt --upgrade（只增不删）"],
                "auto": True,
            }
        )
    if ids.get("cache_location", {}).get("status") == "fail":
        fixes.append(
            {
                "id": "move_cache_paths",
                "title": "把缓存/临时目录改到 E 盘（工作目录下）",
                "description": "修改 config.local.json：paths.cache_root / paths.temp_dir 指向工作目录；修改前备份配置文件",
                "changes": ["备份 config.local.json", "cache_root/temp_dir 指到工作目录"],
                "auto": True,
            }
        )
    if ids.get("comfyui", {}).get("status") == "fail" or ids.get("wangp", {}).get("status") == "fail":
        fixes.append(
            {
                "id": "open_settings_hint",
                "title": "填写 ComfyUI / WanGP 路径",
                "description": "路径探测由安装脚本完成（会弹窗选择文件夹）；这里只提示去设置页核对路径",
                "changes": ["提示：在设置页填写或重跑安装脚本"],
                "auto": False,
            }
        )
    if ids.get("torch", {}).get("status") == "fail":
        fixes.append(
            {
                "id": "torch_cu128_hint",
                "title": "升级 PyTorch 到 cu128/cu130（需你确认，脚本自动备份约束文件）",
                "description": "RTX 5070 (sm_120) 需要 PyTorch ≥2.7 + cu128（或 cu130 + 驱动≥580）。属于大改动，建议在 ComfyUI 目录按官网命令手动执行，工作台只给出命令。",
                "changes": ["不改动文件；只给出命令：pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128（在 ComfyUI 的 Python 环境执行）"],
                "auto": False,
            }
        )
    if ids.get("comfy_cli_flags", {}).get("status") == "fail":
        fixes.append(
            {
                "id": "remove_deprecated_flags",
                "title": "移除已废弃的 --normalvram 启动参数",
                "description": "ComfyUI PR #13922（2026-05-16）已移除 --normalvram，新版传它会在启动时直接报错。这里只从 config.local.json 的 comfyui.extra_args 里删掉该参数（先备份配置，可回滚）。",
                "changes": ["备份 config.local.json", "comfyui.extra_args 去掉 --normalvram"],
                "auto": True,
            }
        )
    return fixes


def apply_fixes(config, fix_ids: list[str], checks: list[dict] | None = None, runner: Callable | None = None) -> dict:
    """执行修复：先备份 config.local.json 等文件到 backup_dir/doctor_<ts>/，再应用；不删除任何文件。"""
    backup_id = time.strftime("doctor_%Y%m%d_%H%M%S")
    bdir = config.backup_dir / backup_id
    bdir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"backup_id": backup_id, "created_at": time.time(), "files": [], "changes": []}
    # 备份配置
    if config.path.exists():
        target = bdir / config.path.name
        shutil.copy2(config.path, target)
        manifest["files"].append({"original": str(config.path), "backup": str(target)})
    applied: list[str] = []
    for fid in fix_ids:
        if fid == "move_cache_paths":
            wr = Path(config.work_root)
            config.set("paths.cache_root", str(wr / "缓存"))
            config.set("paths.temp_dir", str(wr / "临时"))
            applied.append(fid)
            manifest["changes"].append("cache_root/temp_dir 改到工作目录")
        elif fid == "install_deps":
            pip_index = config.get("network.pypi_index", "https://pypi.tuna.tsinghua.edu.cn/simple")
            req = Path(__file__).resolve().parent.parent / "requirements.txt"
            cmd = [sys.executable, "-m", "pip", "install", "-i", pip_index, "-r", str(req), "--upgrade"]
            rc, out, err = _run(cmd, timeout=600, runner=runner)
            applied.append(fid)
            manifest["changes"].append(f"pip install 退出码 {rc}：" + (err or out)[-300:])
        elif fid == "remove_deprecated_flags":
            old_args = list(config.get("comfyui.extra_args", []) or [])
            new_args = [a for a in old_args if str(a).strip().lower() != "--normalvram"]
            config.set("comfyui.extra_args", new_args)
            applied.append(fid)
            manifest["changes"].append(f"comfyui.extra_args 去掉 --normalvram：{old_args} → {new_args}")
        else:
            manifest["changes"].append(f"{fid}：仅提示项，未自动改动")
    config.save()
    manifest["applied"] = applied
    (bdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def list_backups(config) -> list[dict]:
    out = []
    bdir = config.backup_dir
    if bdir.exists():
        for d in sorted(bdir.glob("doctor_*"), reverse=True):
            mf = d / "manifest.json"
            if mf.exists():
                try:
                    out.append(json.loads(mf.read_text(encoding="utf-8")))
                except Exception:
                    pass
    return out


def _backup_dir_for(config, backup_id: str) -> Path:
    """安全地把 backup_id 解析为备份目录：只允许单层目录名，绝不允许 ../ 或绝对路径穿越。"""
    bid = str(backup_id or "").strip()
    if not bid or bid != Path(bid).name or "/" in bid or "\\" in bid or ".." in bid or bid.startswith("."):
        raise FileNotFoundError("备份 id 不合法（只接受备份目录里的目录名）")
    root = Path(config.backup_dir).resolve()
    bdir = (root / bid).resolve()
    if root not in bdir.parents:
        raise FileNotFoundError(f"找不到备份 {backup_id}")
    if not bdir.is_dir():
        raise FileNotFoundError(f"找不到备份 {backup_id}")
    return bdir


def rollback(config, backup_id: str) -> dict:
    """从备份恢复文件（只覆盖备份过的那几个文件）。"""
    bdir = _backup_dir_for(config, backup_id)
    mf = bdir / "manifest.json"
    if not mf.exists():
        raise FileNotFoundError(f"找不到备份 {backup_id}")
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    restored: list[str] = []
    for f in manifest.get("files", []):
        try:
            shutil.copy2(f["backup"], f["original"])
            restored.append(f["original"])
        except Exception:
            pass
    config.load()
    return {"backup_id": backup_id, "restored": restored, "message": "已恢复到备份时的配置"}


# ---------------- 更新与回滚点 ----------------
def plan_update(config, component: str) -> dict:
    """用户主动点「更新」前：记录当前 git commit，作为可回滚点；自动备份设置文件。"""
    if component == "comfyui":
        d = config.get("comfyui.path", "")
    elif component == "wangp":
        d = config.get("wangp.path", "")
    else:
        raise ValueError("component 只能是 comfyui 或 wangp")
    commit = _read_git_commit(d)
    is_git = bool(commit) or (Path(d) / ".git").exists()
    return {
        "component": component,
        "path": d,
        "is_git": is_git,
        "commit": commit,
        "rollback_point": commit or "（非 git 安装：无法用 git 回滚，更新前建议先手动复制整个文件夹备份）",
        "steps": [
            f"1. 已记录回滚点：{commit or '无（非 git）'}",
            "2. 更新前把文件夹内的配置文件备份到工作台 备份/ 目录",
            f"3. 在 {component} 目录执行：git pull --ff-only（仅 git 安装）",
            f"4. 如更新后出问题：git checkout {commit or '<旧版本>' } 或从备份恢复",
        ],
        "note": "工作台不会自动更新；需要你在「环境医生」里明确点击执行。",
    }


def run_component_update(config, component: str, runner: Callable | None = None) -> dict:
    plan = plan_update(config, component)
    if not plan["is_git"]:
        return {"ok": False, "message": "不是 git 安装，工作台不自动更新；请手动更新并先备份整个文件夹。", "plan": plan}
    bdir = config.backup_dir / time.strftime(f"update_{component}_%Y%m%d_%H%M%S")
    bdir.mkdir(parents=True, exist_ok=True)
    d = Path(plan["path"])
    for name in ("extra_model_paths.yaml", "wgp_config.json", "config.local.json"):
        for cand in (d / name, d / "user" / name):
            if cand.exists():
                try:
                    shutil.copy2(cand, bdir / cand.name)
                except Exception:
                    pass
    # v2.0：更新前快照关键依赖（pip freeze，重点盯 numpy/torch），更新后对比，防止升级炸依赖
    py = _component_python(config, component)
    snap_before = snapshot_pip_freeze(py, bdir, "before", runner=runner)
    # 关注点：git pull 必须在组件自己的目录里跑（以前漏传 cwd，会拉错仓库或直接失败）
    rc, out, err = _run(["git", "pull", "--ff-only"], timeout=300, runner=runner, cwd=str(d))
    snap_after = snapshot_pip_freeze(py, bdir, "after", runner=runner)
    diff = diff_pip_freeze(snap_before.get("packages") or {}, snap_after.get("packages") or {})
    try:
        (bdir / "update.log").write_text(out + "\n" + err, encoding="utf-8")
    except Exception:
        pass
    return {
        "ok": rc == 0,
        "returncode": rc,
        "output": (out + err)[-1000:],
        "rollback_point": plan["commit"],
        "backup_dir": str(bdir),
        "plan": plan,
        "env_snapshot": {
            "before": snap_before.get("path"),
            "after": snap_after.get("path"),
            "before_ok": snap_before.get("ok"),
            "after_ok": snap_after.get("ok"),
            "changed": diff["changed"][:40],
            "warnings": diff["warnings"],
        },
    }


def restore_env_command(backup_id: str, config) -> dict:
    """根据更新前的 pip freeze 快照，给出把关键包装回旧版本的命令（不自动执行）。"""
    bdir = _backup_dir_for(config, backup_id)
    snap = bdir / "pip_freeze_before.txt"
    if not snap.exists():
        raise FileNotFoundError(f"找不到 {backup_id} 的 pip freeze 快照")
    pkgs = parse_pip_freeze(snap.read_text(encoding="utf-8", errors="ignore"))
    pins = [f"{n}=={pkgs[n]}" for n in WATCH_PACKAGES if n in pkgs]
    cmd = "pip install " + " ".join(pins) if pins else ""
    return {"backup_id": backup_id, "snapshot": str(snap), "command": cmd, "note": "只给出命令，不自动执行；请在对应组件的 Python 环境里运行"}


# ---------------- 脱敏诊断包 ----------------
def _redact_paths_in_text(text: str) -> str:
    """把文本里的 Windows 盘符路径与 POSIX 用户目录路径都打码（保留首尾）。"""
    out = re.sub(r"([A-Za-z]:\\[^\s；]+)", lambda m: redact_path(m.group(1)), text or "")
    out = re.sub(r"(?:^|[\s（(：:=])(/(?:home|Users)/[^/\s；]+[^\s；]*)", lambda m: m.group(0)[: len(m.group(0)) - len(m.group(1))] + redact_path(m.group(1)), out)
    return out


def build_diagnostic_bundle(config, checks: list[dict], inventory: dict | None = None) -> dict:
    """导出 JSON 诊断包：不含任何 API Key、个人路径（路径打码）。"""
    env_keys = ["HF_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "GRADIO_TEMP_DIR", "TEMP", "TMP", "npm_config_cache", "HF_ENDPOINT", "CUDA_VISIBLE_DEVICES"]
    env_masked = {k: redact_path(os.environ[k]) for k in env_keys if k in os.environ}
    sanitized_checks = []
    for c in checks:
        cc = dict(c)
        for k in ("detail", "suggestion"):
            cc[k] = _redact_paths_in_text(cc.get(k, ""))
        sanitized_checks.append(cc)
    inv_safe = None
    if inventory:
        inv_safe = {"total_files": inventory.get("total_files"), "categories": {k: [{"name": f["name"], "size_gb": f["size_gb"], "integrity": f.get("integrity")} for f in v] for k, v in (inventory.get("categories") or {}).items()}}
    bundle = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "app_version": __version__,
        "unverified_note": "涉及本机 GPU/ComfyUI/WanGP 实际运行的项目均未验证，等本机实测",
        "platform": {"system": platform.system(), "release": platform.release(), "python": platform.python_version()},
        "env_selected": env_masked,
        "checks": sanitized_checks,
        "models_inventory": inv_safe,
        "secrets_included": False,
        "bridge_token_included": False,
    }
    # 双重保险：把已知密钥（含 Bridge Token）在整包里再脱敏一遍
    try:
        from .security import redact_text

        secrets_list = [str(config.get("bridge.token", "") or ""), str(config.get("network.hf_token", "") or ""), str(config.get("network.civitai_api_key", "") or "")]
        raw = json.dumps(bundle, ensure_ascii=False)
        for s in secrets_list:
            if s and len(s) >= 6:
                raw = raw.replace(s, "***已隐藏***")
        bundle = json.loads(raw)
    except Exception:
        pass
    return bundle
