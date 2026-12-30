"""自动调教：偏好记忆（A/B 对比后记住更好的一组参数）+ 本地历史耗时/显存统计（绝不编造估计）。"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any


class PreferenceStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "preferences.json"
        self.data: dict[str, Any] = {"styles": {}, "ab_history": [], "run_stats": {}}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update({k: loaded.get(k, self.data.get(k)) for k in ("styles", "ab_history", "run_stats")})
            except Exception:
                pass

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 偏好记忆 ----------
    def get_preferred(self, style_id: str) -> dict | None:
        rec = self.data["styles"].get(style_id)
        return dict(rec["params"]) if rec and rec.get("params") else None

    def set_preferred(self, style_id: str, params: dict, source: str = "manual") -> dict:
        keep = {k: params[k] for k in ("steps", "cfg", "sampler", "scheduler", "aspect", "width", "height", "negative", "quality_tags", "lora", "lora_strength", "auto_upscale", "denoise") if k in params}
        rec = {"params": keep, "source": source, "updated_at": time.time()}
        self.data["styles"][style_id] = rec
        self.save()
        return rec

    def clear_preferred(self, style_id: str) -> None:
        if style_id in self.data["styles"]:
            del self.data["styles"][style_id]
            self.save()

    def record_ab_choice(self, style_id: str, candidates: list[dict], winner_index: int) -> dict:
        """用户点选了 A/B 里更好看的一组 → 记住为下次该风格默认参数。"""
        if not candidates or not (0 <= winner_index < len(candidates)):
            raise ValueError("winner_index 超出候选范围")
        winner = candidates[winner_index]
        params = winner.get("params") if isinstance(winner, dict) and "params" in winner else winner
        rec = self.set_preferred(style_id, params, source="ab_choice")
        self.data["ab_history"].append(
            {
                "style_id": style_id,
                "candidates": [c.get("params", c) if isinstance(c, dict) else c for c in candidates],
                "winner_index": winner_index,
                "ts": time.time(),
            }
        )
        self.data["ab_history"] = self.data["ab_history"][-100:]
        self.save()
        return {"style_id": style_id, "remembered": rec["params"], "winner_index": winner_index}

    # ---------- 本地历史耗时/显存（只记自己跑过的，不编造） ----------
    def record_run(
        self,
        kind: str,
        style_id: str,
        seconds: float,
        vram_free_mb: float | None = None,
        vram_used_mb: float | None = None,
        size: str = "",
        retries: int = 0,
        *,
        success: bool = True,
        oom: bool = False,
        vram_peak_mb: float | None = None,
    ) -> None:
        key = f"{kind}:{style_id}"
        arr = self.data["run_stats"].setdefault(key, [])
        arr.append(
            {
                "ts": time.time(),
                "seconds": round(float(seconds), 2),
                "vram_free_mb": round(vram_free_mb, 1) if vram_free_mb is not None else None,
                "vram_used_mb": round(vram_used_mb, 1) if vram_used_mb is not None else None,
                "size": size,
                "retries": retries,
                "success": bool(success),
                "oom": bool(oom),
                "vram_peak_mb": round(vram_peak_mb, 1) if vram_peak_mb is not None else (round(vram_used_mb, 1) if vram_used_mb is not None else None),
            }
        )
        self.data["run_stats"][key] = arr[-200:]
        self.save()

    def run_stats_summary(self, kind: str, style_id: str) -> dict:
        arr = self.data["run_stats"].get(f"{kind}:{style_id}") or []
        if not arr:
            return {"available": False, "count": 0, "note": "暂无本机历史记录（只统计你在本机跑过的任务，不估算）"}
        secs = [a["seconds"] for a in arr]
        vram = [a["vram_free_mb"] for a in arr if a.get("vram_free_mb") is not None]
        return {
            "available": True,
            "count": len(arr),
            "median_seconds": round(statistics.median(secs), 1),
            "last_seconds": secs[-1],
            "median_vram_free_mb": round(statistics.median(vram), 1) if vram else None,
            "note": "基于你自己的历史运行记录（本机实测数据，不是估算）",
        }


    # ---------- v3.0：本机性能历史总览（只统计真跑过的，不估算） ----------
    def stats_overview(self) -> dict:
        """按任务类型汇总：次数、成功/失败/OOM、耗时中位数与最大、显存峰值。

        没有任何记录时明确写「暂无实测记录，不估算」——绝不编造基准。
        """
        buckets: dict[str, dict] = {}
        for key, arr in (self.data.get("run_stats") or {}).items():
            kind = key.split(":", 1)[0]
            b = buckets.setdefault(kind, {"runs": 0, "success": 0, "failed": 0, "oom": 0, "seconds": [], "vram_peak": [], "styles": {}})
            for rec in arr or []:
                b["runs"] += 1
                if rec.get("success", True):
                    b["success"] += 1
                else:
                    b["failed"] += 1
                if rec.get("oom"):
                    b["oom"] += 1
                try:
                    b["seconds"].append(float(rec.get("seconds") or 0))
                except Exception:
                    pass
                vp = rec.get("vram_peak_mb")
                if vp is None:
                    vp = rec.get("vram_used_mb")
                if vp is not None:
                    try:
                        b["vram_peak"].append(float(vp))
                    except Exception:
                        pass
                b["styles"][key.split(":", 1)[-1]] = b["styles"].get(key.split(":", 1)[-1], 0) + 1
        items = []
        for kind, b in buckets.items():
            secs = sorted(b["seconds"])
            out = {
                "kind": kind,
                "runs": b["runs"],
                "success": b["success"],
                "failed": b["failed"],
                "oom": b["oom"],
                "styles": b["styles"],
            }
            if secs:
                out["median_seconds"] = round(statistics.median(secs), 1)
                out["p90_seconds"] = round(secs[min(len(secs) - 1, int(len(secs) * 0.9))], 1)
                out["max_seconds"] = round(max(secs), 1)
                out["last_seconds"] = round(secs[-1], 1)
            if b["vram_peak"]:
                out["max_vram_mb"] = round(max(b["vram_peak"]), 1)
                out["median_vram_mb"] = round(statistics.median(b["vram_peak"]), 1)
            items.append(out)
        return {
            "items": items,
            "available": bool(items),
            "note": "只统计你在本机真跑过的任务（耗时来自实际执行，显存来自 nvidia-smi/pynvml 采样），不估算、不基准测试。"
            if items
            else "暂无实测记录，不估算：跑过任务后这里才会出现耗时 / 显存峰值 / 成功与 OOM 次数。",
            "source": "preferences.json → run_stats",
        }
