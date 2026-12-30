"""显存监控：优先 nvidia-smi，其次 pynvml；没有 GPU 时优雅降级。"""
from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any, Callable


def parse_nvidia_smi(output: str) -> list[dict[str, Any]]:
    """解析 `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`。"""
    gpus: list[dict[str, Any]] = []
    for line in (output or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(float(parts[0]))
            total = float(parts[2])
            used = float(parts[3])
            free = float(parts[4])
        except ValueError:
            continue
        gpus.append(
            {
                "index": idx,
                "name": ", ".join(parts[1:-3]) if len(parts) > 5 else parts[1],
                "total_mb": total,
                "used_mb": used,
                "free_mb": free,
            }
        )
    return gpus


def parse_pynvml(gpus_raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for g in gpus_raw:
        out.append(
            {
                "index": int(g["index"]),
                "name": g["name"],
                "total_mb": round(g["total"] / 1024 / 1024, 1),
                "used_mb": round(g["used"] / 1024 / 1024, 1),
                "free_mb": round(g["free"] / 1024 / 1024, 1),
            }
        )
    return out


class GpuMonitor:
    """真实显存查询；构造时可注入 runner 便于测试。"""

    def __init__(self, nvidia_smi: str | None = None, runner: Callable | None = None):
        self.nvidia_smi = nvidia_smi or "nvidia-smi"
        self.runner = runner or subprocess.run

    def _query_nvidia_smi(self) -> list[dict[str, Any]] | None:
        exe = shutil.which(self.nvidia_smi) or self.nvidia_smi
        cmd = [
            exe,
            "--query-gpu=index,name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        try:
            res = self.runner(cmd, capture_output=True, text=True, timeout=5)
            if getattr(res, "returncode", 1) != 0:
                return None
            gpus = parse_nvidia_smi(getattr(res, "stdout", ""))
            return gpus or None
        except Exception:
            return None

    def _query_pynvml(self) -> list[dict[str, Any]] | None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            raw = []
            for i in range(count):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                name = pynvml.nvmlDeviceGetName(h)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", "ignore")
                raw.append({"index": i, "name": name, "total": mem.total, "used": mem.used, "free": mem.free})
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            return parse_pynvml(raw) if raw else None
        except Exception:
            return None

    def query(self) -> dict[str, Any]:
        gpus = self._query_nvidia_smi()
        backend = "nvidia-smi"
        if gpus is None:
            gpus = self._query_pynvml()
            backend = "pynvml"
        if not gpus:
            return {
                "available": False,
                "backend": None,
                "gpus": [],
                "total_mb": 0.0,
                "used_mb": 0.0,
                "free_mb": None,
                "note": "没有检测到 NVIDIA 显卡驱动或 nvidia-smi（可能不在本机，或驱动未装好）；显存互斥会自动跳过等待。",
            }
        return {
            "available": True,
            "backend": backend,
            "gpus": gpus,
            "total_mb": sum(g["total_mb"] for g in gpus),
            "used_mb": sum(g["used_mb"] for g in gpus),
            "free_mb": sum(g["free_mb"] for g in gpus),
        }

    def free_mb(self) -> float | None:
        q = self.query()
        if not q["available"]:
            return None
        return float(q["free_mb"])
