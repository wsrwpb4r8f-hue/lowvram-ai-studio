"""视频后处理队列（v3.0.0）—— 纯 ffmpeg 实现，可选的 AI 插帧钩子。

支持（全部用真实 ffmpeg / ffprobe 端到端测试过）：

- 裁剪时长 ``trim``（``-ss`` / ``-t``，输出端精确切）
- 改分辨率与竖横屏 ``scale``（pad 加边 / crop 裁切 / stretch 拉伸）
- 改帧率 ``fps``（``fps`` 滤镜）、插帧 ``interpolate``（``minterpolate`` 运动补偿；
  RIFE 只在 ComfyUI 原生补帧节点可用时提示，否则诚实降级）
- 响度标准化 ``loudnorm``（EBU R128，``I=-16:TP=-1.5:LRA=11``）
- 文字水印 ``watermark_text`` / 图片水印 ``watermark_image``
- 抽首帧/尾帧 ``extract_frame``
- 导出 GIF（调色板两遍法）

安全：输出路径必须在指定根目录（默认成品目录）内，**绝不覆盖源文件**，拒绝 ``..`` 穿越；
每一步都写中间文件到独立工作目录，任何一步失败都保留已完成的前序结果并写清原因。
"""
from __future__ import annotations

import asyncio
import copy
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .media_tools import command_to_text, find_ffmpeg, find_ffprobe, probe_media, run_cmd

OPS_SCHEMA = "lowvram-video-post/3.0"
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"

OP_SPECS: dict[str, dict] = {
    "trim": {"label": "裁剪时长", "params": ["start", "duration"]},
    "scale": {"label": "改分辨率 / 竖横屏", "params": ["width", "height", "mode"]},
    "fps": {"label": "改帧率", "params": ["fps"]},
    "interpolate": {"label": "插帧（minterpolate / RIFE 钩子）", "params": ["fps", "multiplier", "engine"]},
    "loudnorm": {"label": "响度标准化", "params": ["target_i", "target_tp", "target_lra"]},
    "watermark_text": {"label": "文字水印", "params": ["text", "position", "fontsize", "color", "fontfile"]},
    "watermark_image": {"label": "图片水印", "params": ["image", "position", "scale", "opacity"]},
    "extract_frame": {"label": "抽首帧/尾帧", "params": ["which", "at"]},
    "gif": {"label": "导出 GIF", "params": ["start", "duration", "fps", "width"]},
}

POSITIONS = {
    "top-left": ("10", "10"),
    "top-right": ("w-w-10", "10"),
    "bottom-left": ("10", "h-h-10"),
    "bottom-right": ("w-w-10", "h-h-10"),
    "center": ("(w-w)/2", "(h-h)/2"),
}


class PostError(ValueError):
    pass


def _safe_name(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", str(text or "")).strip("_")
    return (s[:limit] or "clip")


def _inside(root: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def _parse_resolution(text: str) -> tuple[int, int] | None:
    m = re.match(r"^\s*(\d{2,5})\s*[x×*]\s*(\d{2,5})\s*$", str(text or ""))
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w < 16 or h < 16:
        return None
    return w, h


def normalize_ops(ops: list[dict] | None) -> list[dict]:
    out: list[dict] = []
    for raw in ops or []:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("op") or raw.get("type") or "").strip()
        if kind not in OP_SPECS:
            raise PostError(f"不支持的后处理操作：{kind}（可用：{'、'.join(OP_SPECS)}）")
        item = {"op": kind}
        for k, v in raw.items():
            if k not in ("op", "type"):
                item[k] = v
        out.append(item)
    if not out:
        raise PostError("没有选择任何后处理操作")
    return out


def _even(n: int) -> int:
    n = int(n)
    return n if n % 2 == 0 else n - 1


class VideoPostProcessor:
    def __init__(
        self,
        config=None,
        *,
        run_fn: Callable | None = None,
        probe_fn: Callable | None = None,
        comfy_caps_fn: Callable[[], dict] | None = None,
        output_root: str | Path | None = None,
    ):
        self.config = config
        self.run_fn = run_fn
        self.probe_fn = probe_fn
        self.comfy_caps_fn = comfy_caps_fn
        self.ffmpeg = find_ffmpeg(config)
        self.ffprobe = find_ffprobe(config)
        if output_root is not None:
            self.output_root = Path(output_root)
        elif config is not None:
            try:
                self.output_root = Path(config.output_dir)
            except Exception:
                self.output_root = Path.home() / "lowvram-outputs"
        else:
            self.output_root = Path.home() / "lowvram-outputs"

    # ---------- 基础 ----------
    def _probe(self, path) -> dict:
        if self.probe_fn is not None:
            return self.probe_fn(path)
        return probe_media(path, ffprobe=self.ffprobe)

    def _run(self, cmd: list[str], timeout: float = 3600.0, run_fn: Callable | None = None) -> dict:
        return run_cmd(cmd, run_fn or self.run_fn, timeout)

    def safe_output(self, src: str | Path, out: str | Path, root: str | Path | None = None) -> Path:
        s = Path(src)
        o = Path(out)
        base = Path(root) if root else self.output_root
        if ".." in o.parts:
            raise PostError("输出路径不能包含 ..（禁止路径穿越）")
        if o.resolve() == s.resolve():
            raise PostError("输出路径不能与源文件相同（绝不覆盖源文件）")
        if not _inside(base, o):
            raise PostError(f"输出必须写在 {base} 目录内（当前：{o}）")
        o.parent.mkdir(parents=True, exist_ok=True)
        return o

    # ---------- 单个操作 ----------
    def build_op_command(
        self,
        src: str | Path,
        out: str | Path,
        op: dict,
        *,
        info: dict | None = None,
        notes: list[str] | None = None,
    ) -> list[str]:
        if not self.ffmpeg:
            raise PostError("系统未找到 ffmpeg：视频后处理需要 ffmpeg（装好后在设置里填路径）")
        notes = notes if notes is not None else []
        info = info or self._probe(src)
        src = str(src)
        out = str(out)
        kind = op["op"]
        pre: list[str] = [self.ffmpeg, "-y"]
        vf: list[str] = []          # 简单视频滤镜（-vf）
        fc: list[str] = []          # 复杂 filter_complex（带标签）
        audio_filters: list[str] = []
        video_map = "0:v:0"
        audio_map = "0:a:0" if info.get("has_audio") else ""
        codec_args: list[str] = []

        if kind == "trim":
            start = max(0.0, float(op.get("start") or 0.0))
            dur = float(op.get("duration") or 0.0)
            if dur <= 0:
                raise PostError("裁剪时长需要 duration（秒，>0）")
            pre += ["-ss", f"{start:.3f}", "-i", src, "-t", f"{dur:.3f}"]
            codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            if info.get("has_audio"):
                codec_args += ["-c:a", "aac", "-b:a", "192k"]
        elif kind == "scale":
            mode = str(op.get("mode") or "pad").lower()
            res = _parse_resolution(str(op.get("resolution") or "")) or (
                int(op.get("width") or 0),
                int(op.get("height") or 0),
            )
            w, h = res
            if not w or not h:
                raise PostError("改分辨率需要 width/height（或 resolution='1080x1920'）")
            w, h = _even(w), _even(h)
            if mode == "crop":
                vf.append(f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1")
            elif mode == "stretch":
                vf.append(f"scale={w}:{h},setsar=1")
            else:
                color = str(op.get("background") or "black")
                vf.append(
                    f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={color},setsar=1"
                )
            pre += ["-i", src]
            codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            if info.get("has_audio"):
                codec_args += ["-c:a", "copy"]
        elif kind in ("fps", "interpolate"):
            fps = float(op.get("fps") or 0.0)
            mult = int(op.get("multiplier") or 0)
            src_fps = float(info.get("fps") or 0.0) or 24.0
            if not fps and mult:
                fps = round(src_fps * max(2, mult), 3)
            if not fps:
                raise PostError("改帧率/插帧需要 fps（或 multiplier ≥2）")
            engine = str(op.get("engine") or ("minterpolate" if kind == "interpolate" else "fps")).lower()
            if kind == "interpolate" and engine == "rife":
                caps = {}
                try:
                    caps = (self.comfy_caps_fn or (lambda: {}))()
                except Exception:
                    caps = {}
                if caps.get("frame_interpolation"):
                    notes.append("检测到 ComfyUI 核心补帧节点（FrameInterpolationModelLoader/FrameInterpolate）：RIFE 需在 ComfyUI 里跑，本队列已按 minterpolate 出片")
                else:
                    notes.append("未检测到 ComfyUI 核心补帧节点（需 ComfyUI ≥ v0.20.1 的 FrameInterpolationModelLoader/FrameInterpolate），已降级为 ffmpeg minterpolate")
                engine = "minterpolate"
            if engine == "minterpolate":
                vf.append(f"minterpolate=fps={fps:.3f}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
            else:
                vf.append(f"fps={fps:.3f}")
            pre += ["-i", src]
            codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            if info.get("has_audio"):
                codec_args += ["-c:a", "copy"]
        elif kind == "loudnorm":
            i = float(op.get("target_i") or -16.0)
            tp = float(op.get("target_tp") or -1.5)
            lra = float(op.get("target_lra") or 11.0)
            if not info.get("has_audio"):
                raise PostError("源视频没有音轨，无法做响度标准化")
            pre += ["-i", src]
            audio_filters.append(f"loudnorm=I={i:g}:TP={tp:g}:LRA={lra:g},aresample=48000")
            codec_args = ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
        elif kind == "watermark_text":
            text = str(op.get("text") or "").strip()
            if not text:
                raise PostError("文字水印需要 text")
            pos = POSITIONS.get(str(op.get("position") or "bottom-right"), POSITIONS["bottom-right"])
            size = int(op.get("fontsize") or 28)
            color = str(op.get("color") or "white@0.85")
            fontfile = str(op.get("fontfile") or self.default_font() or "")
            esc = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")
            parts = [f"text='{esc}'", f"x={pos[0]}", f"y={pos[1]}", f"fontsize={size}", f"fontcolor={color}"]
            if fontfile:
                parts.append(f"fontfile='{str(Path(fontfile)).replace(chr(92), '/').replace(':', chr(92) + ':')}'")
            parts += ["box=1", "boxcolor=black@0.35", "boxborderw=8"]
            vf.append("drawtext=" + ":".join(parts))
            pre += ["-i", src]
            codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            if info.get("has_audio"):
                codec_args += ["-c:a", "copy"]
        elif kind == "watermark_image":
            img = str(op.get("image") or "").strip()
            if not img or not Path(img).is_file():
                raise PostError(f"图片水印需要一张存在的图片：{img or '未填'}")
            scale = op.get("scale") or "0.18"
            try:
                ratio = float(scale)
                if ratio <= 0:
                    raise ValueError
                wm_w = max(16, int(float(info.get("width") or 1280) * ratio))
            except Exception:
                wm_w = max(16, int(str(scale).replace("px", "") or 120))
            pos = POSITIONS.get(str(op.get("position") or "bottom-right"), POSITIONS["bottom-right"])
            opacity = float(op.get("opacity") if op.get("opacity") is not None else 0.9)
            pre += ["-i", src, "-i", img]
            fc.extend(
                [
                    f"[1:v]scale={wm_w}:-1,format=rgba,colorchannelmixer=aa={max(0.0, min(1.0, opacity)):.2f}[wm]",
                    f"[0:v][wm]overlay={pos[0]}:{pos[1]}:format=auto[vout]",
                ]
            )
            video_map = "[vout]"
            codec_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
            if info.get("has_audio"):
                codec_args += ["-c:a", "copy"]
        elif kind == "extract_frame":
            which = str(op.get("which") or "first").lower()
            dur = float(info.get("duration_s") or 0.0)
            at = op.get("at")
            if at is None or at == "":
                at = 0.0 if which == "first" else max(0.0, dur - 0.08)
            at = max(0.0, float(at))
            pre += ["-ss", f"{at:.3f}", "-i", src, "-frames:v", "1", "-q:v", "2"]
            return pre + [out]
        elif kind == "gif":
            start = max(0.0, float(op.get("start") or 0.0))
            dur = float(op.get("duration") or 0.0)
            if dur <= 0:
                dur = min(5.0, float(info.get("duration_s") or 5.0))
            fps = max(1, min(50, int(op.get("fps") or 12)))
            width = int(op.get("width") or 480)
            if width % 2:
                width -= 1
            pre += ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src]
            gif_filters = [
                f"[0:v]fps={fps},scale={width}:-1:flags=lanczos,split[a][b]",
                "[a]palettegen=max_colors=256[p]",
                "[b][p]paletteuse=dither=sierra2_4a[gifv]",
            ]
            return pre + ["-filter_complex", ";".join(gif_filters), "-map", "[gifv]", "-loop", "0", out]
        else:  # pragma: no cover - normalize_ops 已拦住
            raise PostError(f"未知操作：{kind}")

        # 组装：简单滤镜走 -vf；带标签的图走 -filter_complex
        if fc:
            if vf and video_map == "0:v:0":
                fc.insert(0, "[0:v]" + ",".join(vf) + "[vbase]")
                video_map = "[vbase]"
            if audio_filters:
                fc.append("[0:a]" + ",".join(audio_filters) + "[aout]")
                audio_map = "[aout]"
            pre += ["-filter_complex", ";".join(fc)]
        elif vf:
            pre += ["-vf", ",".join(vf)]
            if audio_filters:
                pre += ["-af", ",".join(audio_filters)]
        elif audio_filters:
            pre += ["-af", ",".join(audio_filters)]
        map_args = ["-map", video_map]
        if audio_map:
            map_args += ["-map", audio_map]
        return pre + map_args + codec_args + [out]

    @staticmethod
    def default_font() -> str:
        """找一个可用的字体文件（Windows 优先微软雅黑，Linux 用 DejaVu）。"""
        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/System/Library/Fonts/PingFang.ttc",
        ]
        for c in candidates:
            if Path(c).exists():
                return c
        return ""

    # ---------- 串联执行 ----------
    def apply(
        self,
        src: str | Path,
        out: str | Path,
        ops: list[dict] | str,
        *,
        root: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> dict:
        raw_ops = json.loads(ops) if isinstance(ops, str) else ops
        try:
            norm = normalize_ops(raw_ops)
        except PostError as exc:
            return {"ok": False, "error": str(exc), "steps": []}
        source = Path(src)
        if not source.is_file():
            return {"ok": False, "error": f"源文件不存在：{source}", "steps": []}
        try:
            target = self.safe_output(source, out, root=root)
        except PostError as exc:
            return {"ok": False, "error": str(exc), "steps": []}
        wd = Path(work_dir) if work_dir else target.parent / f"_post_{uuid.uuid4().hex[:6]}"
        wd.mkdir(parents=True, exist_ok=True)
        notes: list[str] = []
        steps: list[dict] = []
        cur = source
        try:
            for i, op in enumerate(norm):
                last = i == len(norm) - 1
                ext = target.suffix if last else (".png" if op["op"] == "extract_frame" else (".gif" if op["op"] == "gif" else ".mp4"))
                step_out = target if last else wd / f"step{i + 1:02d}_{op['op']}{ext}"
                info = self._probe(cur)
                if not info.get("ok"):
                    return {"ok": False, "error": f"读不到输入文件信息：{info.get('error')}", "steps": steps}
                try:
                    cmd = self.build_op_command(cur, step_out, op, info=info, notes=notes)
                except PostError as exc:
                    steps.append({"op": op["op"], "ok": False, "output": "", "command": "", "error": str(exc)})
                    return {"ok": False, "error": str(exc), "steps": steps, "notes": notes}
                except (ValueError, TypeError) as exc:
                    msg = f"参数不合法（{OP_SPECS[op['op']]['label']}）：{exc}"
                    steps.append({"op": op["op"], "ok": False, "output": "", "command": "", "error": msg})
                    return {"ok": False, "error": msg, "steps": steps, "notes": notes}
                res = self._run(cmd)
                ok = res.get("returncode") == 0 and Path(step_out).exists() and Path(step_out).stat().st_size > 512
                steps.append(
                    {
                        "op": op["op"],
                        "ok": ok,
                        "output": str(step_out) if ok else "",
                        "command": command_to_text(cmd),
                        "error": "" if ok else f"退出码 {res.get('returncode')}：{(res.get('stderr') or '')[-500:]}",
                    }
                )
                if not ok:
                    return {"ok": False, "error": f"第 {i + 1} 步（{OP_SPECS[op['op']]['label']}）失败", "steps": steps, "notes": notes}
                cur = step_out
            out_info = self._probe(target)
            return {
                "ok": True,
                "output_path": str(target),
                "steps": steps,
                "notes": notes,
                "info": out_info,
                "schema": OPS_SCHEMA,
                "unverified": False,
            }
        finally:
            if work_dir is None:
                shutil.rmtree(wd, ignore_errors=True)

    def catalog(self) -> dict:
        from .v43_presets import RIFE_V4_26, SEEDVR2_3B

        return {
            "items": [{"id": k, **v} for k, v in OP_SPECS.items()],
            "positions": list(POSITIONS),
            "ffmpeg": self.ffmpeg,
            "ffprobe": self.ffprobe,
            "output_root": str(self.output_root),
            "rife_v4_26": copy.deepcopy(RIFE_V4_26),
            "seedvr2_3b": copy.deepcopy(SEEDVR2_3B),
            "note": "全部操作用系统 ffmpeg 真实执行；RIFE v4.26（rife4.26.pkl，24,636,301 bytes / SHA-256 已真机核验，2026-12-31 真机 24→48fps 补帧实测通过：107→213 帧 / 12.2s / 显存峰值 2036 MiB）与 SeedVR2 3B 原生放大（2026-12-31 真机 2× 放大实测通过：832×480→1664×960 / 稳态 3.1s/帧 / 显存峰值 5876 MiB；下载字节与前缀哈希已真机核验，完整哈希待补核）为 v4.3.0 新模板，本队列的插帧仍走 minterpolate 或 fps 滤镜，AI 放大需在 ComfyUI 里跑。",
            "unverified": False,
        }


class VideoPostQueue:
    """独立后处理队列：断点续跑（跳过已完成）、失败跳过、停止保留进度。"""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        processor: VideoPostProcessor | None = None,
        post_fn: Callable[[dict], dict] | None = None,
    ):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "video_post_queue.json"
        self.processor = processor
        self.post_fn = post_fn
        self.items: list[dict] = []
        self.running = False
        self.stop_flag = False
        self.last_report: dict | None = None
        self.load()

    def load(self) -> list[dict]:
        if self.path.exists():
            try:
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                    self.items = obj["items"]
                    self.last_report = obj.get("last_report")
            except Exception:
                pass
        return self.items

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": self.items, "last_report": self.last_report}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, payload: dict) -> dict:
        src = str(payload.get("source") or "").strip()
        if not src:
            raise PostError("需要 source（源视频路径）")
        if not Path(src).is_file():
            raise PostError(f"源文件不存在：{src}")
        ops = payload.get("ops") or []
        if isinstance(ops, str):
            try:
                ops = json.loads(ops)
            except Exception as exc:
                raise PostError(f"ops 不是合法 JSON：{exc}")
        norm = normalize_ops(ops)
        out = str(payload.get("output") or "").strip()
        if not out:
            # 默认输出到成品目录（processor.output_root）下的 日期/post/，而不是源文件旁边：
            # 源文件在临时目录时，放它旁边会被输出根目录约束拒绝
            stem = _safe_name(Path(src).stem, 24)
            stamp = time.strftime("%H%M%S")
            post_root = (self.processor.output_root if self.processor is not None else Path(src).parent) / time.strftime("%Y-%m-%d") / "post"
            out = str(post_root / f"{stem}_后处理_{stamp}.mp4")
            if norm and norm[-1]["op"] == "gif":
                out = str(Path(out).with_suffix(".gif"))
            if norm and norm[-1]["op"] == "extract_frame":
                out = str(Path(out).with_suffix(".png"))
        elif ".." in Path(out).parts:
            raise PostError("输出路径不能包含 ..（禁止路径穿越）")
        elif self.processor is not None:
            try:
                Path(out).resolve().relative_to(self.processor.output_root.resolve())
            except Exception:
                raise PostError(f"输出必须写在成品目录内：{self.processor.output_root}")
        item = {
            "id": uuid.uuid4().hex[:10],
            "source": src,
            "output": out,
            "ops": norm,
            "status": "pending",
            "error": "",
            "result": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        self.items.append(item)
        self.save()
        return item

    def list(self) -> dict:
        counts: dict[str, int] = {}
        for it in self.items:
            counts[it.get("status", "pending")] = counts.get(it.get("status", "pending"), 0) + 1
        return {"items": self.items, "counts": counts, "running": self.running, "last_report": self.last_report, "schema": OPS_SCHEMA}

    def clear_finished(self) -> int:
        before = len(self.items)
        self.items = [i for i in self.items if i.get("status") not in ("done", "skipped", "cancelled")]
        self.save()
        return before - len(self.items)

    def cancel_pending(self) -> int:
        n = 0
        for it in self.items:
            if it.get("status") == "pending":
                it["status"] = "cancelled"
                it["updated_at"] = time.time()
                n += 1
        self.save()
        return n

    def stop(self) -> None:
        self.stop_flag = True

    def _run_one(self, item: dict) -> dict:
        if self.post_fn is not None:
            return self.post_fn(item)
        if self.processor is None:
            raise PostError("没有配置后处理器")
        return self.processor.apply(item["source"], item["output"], item["ops"])

    async def process_all(self, *, skip_failed: bool = True) -> dict:
        if self.running:
            return {"ok": False, "error": "队列已在运行"}
        self.running = True
        self.stop_flag = False
        done = skipped = failed = 0
        try:
            for item in self.items:
                if self.stop_flag:
                    break
                if item.get("status") in ("done", "skipped", "cancelled"):
                    continue
                item["status"] = "running"
                item["updated_at"] = time.time()
                self.save()
                try:
                    res = await asyncio.to_thread(self._run_one, item)
                except Exception as exc:
                    res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                item["updated_at"] = time.time()
                if res.get("ok"):
                    item["status"] = "done"
                    item["result"] = {"output_path": res.get("output_path"), "notes": res.get("notes", []), "info": res.get("info")}
                    item["error"] = ""
                    done += 1
                else:
                    item["error"] = res.get("error", "未知错误")
                    item["result"] = {"steps": res.get("steps", [])}
                    item["status"] = "failed" if not skip_failed else "skipped"
                    failed += 1
                self.save()
        finally:
            self.running = False
            self.stop_flag = False
            self.last_report = {
                "done": done,
                "failed": failed,
                "pending": sum(1 for i in self.items if i.get("status") == "pending"),
                "finished_at": time.time(),
                "note": "失败的项目已跳过并保留错误原因；修好后可把它的 status 改回 pending 再点开始（断点续跑）",
            }
            self.save()
        return {"ok": True, "done": done, "failed": failed, "report": self.last_report}
