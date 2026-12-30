"""WanGP 生视频接入（CLI headless 独立子进程，不嵌入 WanGP 网页）。

依据（2026-12 查阅）：
- docs/CLI.md：`python wgp.py --process <queue.zip 或 settings.json> --output-dir <目录> [--dry-run] [--verbose 0-2]`
  - **不接受裸 prompt 参数**，必须传「导出的设置 JSON」或「队列 ZIP」；退出码 0 成功 / 1 错误 / 130 中断。
- docs/SETTINGS.md：settings 字段 model_type / prompt / resolution / num_inference_steps /
  video_length / force_fps / image_prompt_type("S") / image_start 等。
- docs/API.md：另有进程内 Python API `shared.api.init(root=...).submit_task(settings)`；
  本工作台不把 WanGP 依赖装进自己的环境，所以走独立子进程 CLI。
- LICENSE.txt：WanGP Community License 2.0（界面与 README 必须声明使用了 WanGP）。
- 低显存启动参数：--profile 4（默认）/4.5/5，--quantize-transformer，--preload，--attention，
  --perc-reserved-mem-max，--max-vram，--max-ram。

注意：真实 WanGP 调用未在本沙盒实测（未验证，等本机实测）。
"""
from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .error_translator import is_oom_text
from .wangp_features import normalize_profile

PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\]\s*(.*?)(?:\|\s*(.*))?$")
QUEUE_DONE_RE = re.compile(r"Queue completed:\s*(\d+)/(\d+)\s*tasks(?:.*?in\s*([0-9hms ]+))?")
TASK_DONE_RE = re.compile(r"Task (\d+) completed", re.IGNORECASE)
VIDEO_SAVED_RE = re.compile(r"Video saved|Image saved|Saved to (.+)$", re.IGNORECASE)

# H3 8GB 参考：5s（124 帧）约 5–6GB；15s @832x480 约 8–9GB（8GB 卡偏紧）。未验证等本机实测。
DEFAULT_H3_SETTINGS = {
    "model_type": "minimax_h3_fl2va_pruned",
    "resolution": "832x480",
    "video_length": 124,
    "num_inference_steps": 8,
    "force_fps": "24",
}


@dataclass
class WanGPResult:
    success: bool
    returncode: int
    output_files: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    log_lines: list[str] = field(default_factory=list)
    oom: bool = False
    cancelled: bool = False
    dry_run: bool = False
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "returncode": self.returncode,
            "output_files": self.output_files,
            "duration_s": round(self.duration_s, 2),
            "oom": self.oom,
            "cancelled": self.cancelled,
            "dry_run": self.dry_run,
            "error": self.error,
            "log_tail": self.log_lines[-40:],
        }


REF2VA_MODEL_TOKENS = ("ref2va", "fasth3_omni", "fasth3", "omni")

# v4.3.0（2026-12-30 真机实测 #105）：
# - FastH3-Omni pruned 固定 8 步蒸馏：16 步实测 denoising 仍是 8/8、中间帧与 8 步逐字节相同，
#   步数参数被忽略 → 写死 8，UI 与后端都不给无效的假步数选项。
# - WanGP LoRA 必须放 loras/minimax_h3/ 子目录（放 loras/ 根目录报 missing）；
#   settings 字段名是 activated_loras（不是 loras），权重字符串放 loras_multipliers。
FASTH3_OMNI_FIXED_STEPS = 8
FASTH3_OMNI_STEPS_NOTE = (
    "FastH3-Omni pruned 是固定 8 步蒸馏：真机 16 步实测 denoising 仍是 8/8，中间帧与 8 步逐字节相同"
    "（步数参数被忽略）。v4.3.0 起步数写死 8，界面与后端都不再提供无效的步数选项。"
)
WANGP_LORA_SUBDIR = "minimax_h3"
WANGP_LORA_SUBDIR_TOKENS = ("minimax_h3", "minimax h3", "minimax-h3", "fasth3", "omni", "h3")


def is_fasth3_omni_model(model_type: str | None) -> bool:
    """FastH3-Omni 系（minimax_h3_fasth3_omni / *omni* pruned）判定。"""
    low = str(model_type or "").lower()
    return "fasth3" in low or "omni" in low


def wangp_lora_subdir(model_type: str | None) -> str:
    """WanGP 某个模型家族的 LoRA 子目录名：minimax_h3 / fasth3_omni → ``minimax_h3``。"""
    low = str(model_type or "").lower()
    if any(tok in low for tok in WANGP_LORA_SUBDIR_TOKENS):
        return WANGP_LORA_SUBDIR
    return ""


def resolve_wangp_lora_dir(config, model_type: str | None = None) -> Path:
    """WanGP LoRA 目录：minimax_h3 / fasth3_omni 默认指向 ``loras/minimax_h3/``。"""
    explicit = config.get("paths.loras_dir", "") if config is not None else ""
    root = Path(explicit) if explicit else (Path(config.get("paths.models_root", "")) / "loras")
    sub = wangp_lora_subdir(model_type)
    return root / sub if sub else root


def normalize_wangp_loras(loras: list | None) -> list[dict[str, Any]]:
    """把视频 LoRA 列表统一成 ``[{'name', 'strength'}]``。

    - 名字去掉误填的 ``loras/`` / ``loras/minimax_h3/`` 前缀（WanGP 在模型自己的 LoRA 目录下解析）；
    - 未给权重时：BUNNY Pure 2D Anime / Combat 用真机实测默认 0.6，其余 0.8；
    - 只产出好的条目，保留原顺序去重。
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in loras or []:
        if isinstance(item, str):
            name, raw = item, None
        elif isinstance(item, dict):
            name = str(item.get("name") or item.get("lora") or "")
            raw = item.get("strength", item.get("weight"))
        else:
            continue
        name = str(name or "").strip().replace("\\", "/")
        low = name.lower()
        for pref in ("loras/minimax_h3/", "minimax_h3/", "loras/"):
            if low.startswith(pref):
                name = name[len(pref):]
                break
        if not name or name in seen:
            continue
        seen.add(name)
        if raw is None or raw == "":
            try:
                from .v43_presets import default_video_lora_weight

                w = default_video_lora_weight(name)
            except Exception:
                w = None
            raw = 0.8 if w is None else w
        try:
            strength = round(max(0.0, min(2.0, float(raw))), 3)
        except (TypeError, ValueError):
            strength = 0.8
        out.append({"name": name, "strength": strength})
    return out


def loras_multipliers_string(loras: list[dict[str, Any]]) -> str:
    """WanGP ``loras_multipliers``：空格分隔的权重字符串（保持字符串类型）。"""
    return " ".join(f"{float(it.get('strength', 0.8)):g}" for it in loras or [])


def is_ref2va_model(model_type: str | None) -> bool:
    """v4.1.0：Ref2VA 系模型名判定（大小写不敏感）。

    真机实锤：``minimax_h3_fasth3_omni`` 属于 Ref2VA 系，只传 image_start + image_prompt_type=S
    会报 ``You must provide at least one Reference Image``；必须写 image_refs + video_prompt_type=I。
    """
    low = str(model_type or "").lower()
    return any(tok in low for tok in REF2VA_MODEL_TOKENS)


def build_settings(
    prompt: str,
    *,
    model_type: str = "minimax_h3_fl2va_pruned",
    resolution: str = "832x480",
    frames: int | str = 124,
    steps: int = 8,
    fps: int | str = 24,
    image_path: str | None = None,
    seed: int | None = None,
    low_vram: bool = False,
    ref_images: list[str] | None = None,
    image_prompt_type: str | None = None,
    video_prompt_type: str | None = None,
    loras: list | None = None,
    activated_loras: list | None = None,
    loras_multipliers: str | None = None,
    extra: dict | None = None,
) -> dict:
    """按 docs/SETTINGS.md 构造 WanGP settings JSON。

    v4.3.0 真机修正：
    - FastH3-Omni 系步数写死 8（传进来的 steps 被忽略，不再产生假步数）；
    - 视频 LoRA 写入 ``activated_loras`` + ``loras_multipliers``（不是 ``loras``）。
    """
    steps_i = int(steps)
    if is_fasth3_omni_model(model_type):
        steps_i = FASTH3_OMNI_FIXED_STEPS
    settings: dict[str, Any] = {
        "model_type": model_type,
        "prompt": prompt,
        "resolution": resolution,
        "video_length": frames,
        "num_inference_steps": steps_i,
        "force_fps": str(fps) if fps not in ("auto", "source", "control") else str(fps),
    }
    if seed is not None:
        settings["seed"] = int(seed)
        settings["randomize_seed"] = False
    ref_family = is_ref2va_model(model_type)
    if image_path:
        # 图生视频：首帧（image_prompt_type S + image_start；见 docs/SETTINGS.md）
        settings["image_prompt_type"] = image_prompt_type or "S"
        settings["image_start"] = str(Path(image_path).resolve())
    elif image_prompt_type:
        settings["image_prompt_type"] = image_prompt_type
    # v4.1.0：Ref2VA 系（ref2va / fasth3_omni / fasth3 / omni）把首帧也当参考图写入 image_refs，
    # 并设 video_prompt_type=I（用户明确给的 video_prompt_type 优先，如 KI）。
    refs: list[str] = []
    if ref_family and image_path:
        refs.append(str(Path(image_path).resolve()))
    for p in ref_images or []:
        rp = str(Path(p).resolve())
        if rp not in refs:
            refs.append(rp)
    if refs:
        settings["image_refs"] = refs
        settings["video_prompt_type"] = video_prompt_type or "I"
    elif video_prompt_type:
        settings["video_prompt_type"] = video_prompt_type
    norm_loras = normalize_wangp_loras(list(loras or []) + list(activated_loras or []))
    if norm_loras:
        settings["activated_loras"] = [it["name"] for it in norm_loras]
        settings["loras_multipliers"] = loras_multipliers if loras_multipliers not in (None, "") else loras_multipliers_string(norm_loras)
    if low_vram:
        settings["_low_vram"] = True  # 内部标记，由 build_cli_args 转成低显存启动参数
    if extra:
        extra = dict(extra)
        if "loras" in extra:
            # 防呆：WanGP 没有 loras 字段（会报 missing）——自动改写成 activated_loras + loras_multipliers
            raw_extra_loras = extra.pop("loras")
            if raw_extra_loras and "activated_loras" not in extra and "activated_loras" not in settings:
                norm_extra = normalize_wangp_loras(raw_extra_loras)
                if norm_extra:
                    settings["activated_loras"] = [it["name"] for it in norm_extra]
                    settings["loras_multipliers"] = loras_multipliers_string(norm_extra)
        settings.update(extra)
    return settings


NANOBIND_NOISE_TOKENS = ("nanobind.readthedocs.io", "refleaks")


def _is_bare_nanobind_noise(line: str) -> bool:
    """过滤退出时的 nanobind refleaks 页脚噪音（它常是最后一行，会把真实 traceback 挤没）。"""
    low = str(line or "").lower()
    if not low.strip():
        return False
    if "nanobind.readthedocs.io" in low:
        return True
    return "nanobind" in low and ("refleaks" in low or "leaked" in low)


def error_tail(lines: list[str] | None, max_lines: int = 40, max_chars: int = 4000) -> str:
    """v4.1.0：取子进程输出最后 40 行有意义的日志（去掉尾部空行与 nanobind 页脚噪音，≤4000 字符）。"""
    cleaned = [str(l).rstrip("\r\n") for l in (lines or [])]
    while cleaned and not cleaned[-1].strip():
        cleaned.pop()
    kept = [l for l in cleaned if not _is_bare_nanobind_noise(l)]
    while kept and not kept[-1].strip():
        kept.pop()
    text = "\n".join(kept[-max_lines:]).strip()
    if len(text) > max_chars:
        cut = text[-(max_chars - 1):]
        nl = cut.find("\n")
        if 0 <= nl < len(cut) - 1:
            cut = cut[nl + 1:]
        text = ("…" + cut)[-(max_chars):]
    return text[:max_chars]


def primary_error_line(lines: list[str] | None) -> str:
    """从输出中挑一条最像真实报错的行（忽略 nanobind 噪音）。"""
    kept = [str(l).strip() for l in (lines or []) if str(l).strip() and not _is_bare_nanobind_noise(str(l))]
    for line in reversed(kept):
        low = line.lower()
        if any(tok in low for tok in ("error", "exception", "traceback", "you must provide", "out of memory", "failed", "cuda", "must be")):
            return line
    return kept[-1] if kept else ""


def format_failure_detail(lines: list[str] | None, max_lines: int = 40, max_chars: int = 4000) -> str:
    """组装 job error：关键报错行 + 最后 40 行日志（总长封顶 max_chars）。"""
    tail = error_tail(lines, max_lines=max_lines, max_chars=max_chars)
    if not tail:
        return ""
    head = primary_error_line(lines)
    if head and head not in tail:
        prefix = head + "\n--- WanGP 日志末尾 ---\n"
        room = max(0, max_chars - len(prefix))
        return (prefix + tail[-room:] if room else prefix.rstrip())[:max_chars]
    return tail[:max_chars]


def build_cli_args(settings: dict, *, low_vram_level: int = 0, extra_args: list[str] | None = None, attention: str | None = None, profile: str | None = None) -> list[str]:
    """WanGP 低显存启动参数（docs/CLI.md）。

    profile（v2.0 新增）：显式档位 0/4/4.5/5（0 需 WanGP v18.21+，见 wangp_features）；
    未给 profile 时沿用 v0.1 的 low_vram_level 梯子（1→4.5，2→5）。
    """
    args: list[str] = []
    p = normalize_profile(profile)
    if p is not None:
        return ["--profile", p] + ([str(a) for a in extra_args] if extra_args else [])
    if low_vram_level <= 0 and settings.get("_low_vram"):
        low_vram_level = 1
    if low_vram_level == 1:
        args += ["--profile", "4.5", "--quantize-transformer", "true", "--attention", attention or "sdpa"]
    elif low_vram_level >= 2:
        args += [
            "--profile", "5",
            "--quantize-transformer", "true",
            "--attention", attention or "sdpa",
            "--perc-reserved-mem-max", "0.4",
            "--max-vram", "8",
            "--max-ram", "24",
        ]
    if extra_args:
        args += [str(a) for a in extra_args]
    return args


def clean_settings(settings: dict) -> dict:
    """去掉内部下划线字段，得到真正写给 WanGP 的 settings。"""
    return {k: v for k, v in settings.items() if not str(k).startswith("_")}


def build_command(python_exe: str, wgp_py: str, settings_path: str, output_dir: str, cli_args: list[str] | None = None, *, dry_run: bool = False, verbose: int = 1) -> list[str]:
    cmd = [python_exe, wgp_py, "--process", settings_path, "--output-dir", output_dir, "--verbose", str(verbose)]
    if dry_run:
        cmd.append("--dry-run")
    if cli_args:
        cmd += cli_args
    return cmd


def parse_progress_line(line: str) -> dict | None:
    line = line.strip()
    m = PROGRESS_RE.search(line)
    if m:
        cur, total, phase, sub = int(m.group(1)), int(m.group(2)), m.group(3).strip(), (m.group(4) or "").strip()
        return {
            "type": "progress",
            "current": cur,
            "total": total,
            "percent": round(cur / max(total, 1) * 100, 1),
            "phase": phase,
            "detail": sub,
        }
    m = QUEUE_DONE_RE.search(line)
    if m:
        return {"type": "queue_done", "done": int(m.group(1)), "total": int(m.group(2)), "elapsed": (m.group(3) or "").strip()}
    if VIDEO_SAVED_RE.search(line):
        return {"type": "saved", "message": line}
    if TASK_DONE_RE.search(line):
        return {"type": "task_done", "message": line}
    if "error" in line.lower() or "out of memory" in line.lower():
        return {"type": "log_error", "message": line}
    return None


def find_new_media(output_dir: Path, started_at: float, exts=(".mp4", ".webm", ".mov", ".mkv", ".wav", ".png", ".jpg", ".jpeg")) -> list[str]:
    found: list[str] = []
    if not output_dir.exists():
        return found
    for p in output_dir.rglob("*"):
        try:
            if p.is_file() and p.suffix.lower() in exts and p.stat().st_mtime >= started_at - 2:
                found.append(str(p))
        except OSError:
            continue
    return sorted(found)


class WangPClient:
    """以独立子进程运行 WanGP CLI；可取消。"""

    def __init__(self, wangp_path: str, python_exe: str, script: str = "wgp.py", extra_args: list[str] | None = None, env: dict | None = None, log_cb: Callable[[str, str], Any] | None = None):
        self.wangp_path = Path(wangp_path) if wangp_path else None
        self.python_exe = python_exe
        self.script = script or "wgp.py"
        self.extra_args = extra_args or []
        self.env = env
        self.log_cb = log_cb

    @property
    def wgp_py(self) -> Path | None:
        if not self.wangp_path:
            return None
        return self.wangp_path / self.script

    def available(self) -> bool:
        return bool(self.wgp_py and self.wgp_py.exists() and Path(self.python_exe).exists())

    async def run(
        self,
        settings: dict,
        output_dir: str | Path,
        *,
        work_temp_dir: str | Path | None = None,
        low_vram_level: int = 0,
        profile: str | None = None,
        on_progress: Callable[[dict], Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        timeout: float | None = None,
        dry_run: bool = False,
        started_files: set[str] | None = None,
    ) -> WanGPResult:
        if not self.available():
            return WanGPResult(False, 1, error="WanGP 未就绪：请检查 WanGP 路径与 wgp.py 是否存在")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        temp = Path(work_temp_dir) if work_temp_dir else out_dir
        temp.mkdir(parents=True, exist_ok=True)
        settings_file = temp / f"wangp_settings_{uuid.uuid4().hex[:10]}.json"
        settings_file.write_text(json.dumps(clean_settings(settings), ensure_ascii=False, indent=2), encoding="utf-8")
        cli_args = build_cli_args(settings, low_vram_level=low_vram_level, extra_args=self.extra_args, profile=profile)
        cmd = build_command(self.python_exe, str(self.wgp_py), str(settings_file), str(out_dir), cli_args, dry_run=dry_run)
        t0 = time.time()
        lines: list[str] = []
        oom = False
        cancelled = False
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.wangp_path),
                env=self.env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except Exception as exc:
            return WanGPResult(False, 1, error=f"启动 WanGP 失败：{exc}")

        async def pump():
            nonlocal oom
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                lines.append(line)
                if is_oom_text(line) or "out of memory" in line.lower():
                    oom = True
                if self.log_cb:
                    try:
                        self.log_cb("wangp", line)
                    except Exception:
                        pass
                ev = parse_progress_line(line)
                if ev and on_progress:
                    try:
                        r = on_progress(ev)
                        if asyncio.iscoroutine(r):
                            await r
                    except Exception:
                        pass

        pump_task = asyncio.create_task(pump())
        cancel_task = None
        timed_out = False

        async def watch_cancel():
            nonlocal cancelled
            assert cancel_event is not None
            await cancel_event.wait()
            cancelled = True
            try:
                proc.terminate()
            except Exception:
                pass

        if cancel_event is not None:
            cancel_task = asyncio.create_task(watch_cancel())
        try:
            if timeout:
                await asyncio.wait_for(asyncio.gather(pump_task, proc.wait()), timeout=timeout)
            else:
                await asyncio.gather(pump_task, proc.wait())
        except asyncio.TimeoutError:
            timed_out = True
            try:
                proc.kill()
            except Exception:
                pass
            await pump_task
        except Exception:
            pass
        finally:
            if cancel_task is not None:
                cancel_task.cancel()
            if proc.returncode is None:
                try:
                    await proc.wait()
                except Exception:
                    pass
        rc = proc.returncode if proc.returncode is not None else -1
        duration = time.time() - t0
        # 收尾：若已取消后进程可能还没完全退出
        if cancelled and rc == 0:
            rc = 130
        new_files: list[str] = []
        if not dry_run and rc == 0:
            cand = find_new_media(out_dir, t0 - 1)
            if started_files is not None:
                cand = [c for c in cand if c not in started_files]
            new_files = cand
        err = ""
        if timed_out:
            err = "WanGP 任务超时"
        elif not dry_run and rc != 0 and not cancelled:
            # v4.1.0：保留最后 40 行真实 traceback（过滤 nanobind 页脚噪音），不再只截最后一行
            err = format_failure_detail(lines) or f"WanGP 退出码 {rc}"
        return WanGPResult(
            success=(rc == 0 and not cancelled) or dry_run,
            returncode=rc,
            output_files=new_files,
            duration_s=duration,
            log_lines=lines,
            oom=oom,
            cancelled=cancelled,
            dry_run=dry_run,
            error=err,
        )
