"""一句话 → 分镜 → 成片（Storyboard Pipeline，v2.0.0）。

流程：
  创意/脚本 → 规则引擎拆镜（默认纯离线；可选外部 OpenAI 兼容 LLM）→ 绑定角色卡 + 固定风格/种子策略
  → 逐镜 ComfyUI 出首帧图 → 逐镜推送 WanGP 图生视频（FL2VA 首帧 / Ref2VA 参考图提示词）
  → ffmpeg 拼接（xfade 转场 / 硬切）、可选 BGM 混音、.srt 字幕烧录 → 导出 .mp4 + 工程 .json。

真实 GPU 路径（ComfyUI / WanGP）未在本沙盒实测：runner 通过注入的 image_fn / video_fn 调用，
单测用假函数覆盖全部流程；ffmpeg 合成本沙盒有真实 ffmpeg 9.0，真实跑过；
系统没有 ffmpeg 时优雅降级为「可复制命令 + 播放列表 + .srt」。

提示词依据（第三轮调研 2026-12-30）：
- Ref2VA 六段式：subject_definitions / summary / retention_analysis / detailed_description /
  overall_soundscape / non_diegetic_music（WanGP models/minimax_h3/prompt_enhancer.py）。
- FL2VA：首帧写 `<Picture 1> belongs to [Shot 1] at 0.00 seconds.`，同样带 overall_soundscape / non_diegetic_music。
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import prompt_tools
from .wangp_client import FASTH3_OMNI_FIXED_STEPS, is_fasth3_omni_model, is_ref2va_model

SHOT_TYPES = ["远景", "全景", "中景", "近景", "特写"]
CAMERA_MOVES = ["缓慢推近", "横向平移", "固定机位", "轻微手持跟随", "缓慢拉远", "环绕移动"]
DURATION_CHOICES_FRAMES = (81, 124, 241)  # ≈3.4s / ≈5s / ≈10s @24fps
SCHEMA = "lowvram-storyboard/2.0"
LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11"


# ============================================================
# 规则拆镜
# ============================================================
_NUM_PREFIX = re.compile(r"^\s*(?:镜头?\s*\d+\s*[：:.、)）-]?|\[?\d+\]?[.、)）]\s*|\d+\s*[-–—]\s*|第[一二三四五六七八九十\d]+镜\s*[：:]\s*)")


def _clean_line(s: str) -> str:
    return _NUM_PREFIX.sub("", s.strip()).strip()


def _frames_for_duration(duration_s: float) -> int:
    if duration_s <= 4.2:
        return DURATION_CHOICES_FRAMES[0]
    if duration_s <= 7.5:
        return DURATION_CHOICES_FRAMES[1]
    return DURATION_CHOICES_FRAMES[2]


def split_script(text: str, *, max_shots: int = 8, base_seed: int | None = None) -> list[dict]:
    """把创意/脚本拆成镜头列表（纯规则，离线）。

    - 多行脚本：每行一镜（自动去掉「镜头1：」「1.」等编号）。
    - 单行：按句号/问号/叹号/分号切；太短则按逗号两两合并切。
    - 每镜自动分配：景别（远景→特写循环）、运镜、时长（按字数 3/5/8 秒档）、帧数、种子。
    """
    raw = (text or "").strip()
    if not raw:
        return []
    lines = [ln.strip() for ln in re.split(r"\r?\n", raw) if ln.strip()]
    candidates: list[str] = []
    if len(lines) > 1:
        candidates = [_clean_line(ln) for ln in lines]
    else:
        one = _clean_line(lines[0])
        sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])", one) if s.strip()]
        if len(sents) > 1:
            candidates = sents
        elif len(one) > 26:
            clauses = [c.strip() for c in re.split(r"[，,]", one) if c.strip()]
            # 两两合并成最多 max_shots 镜
            group = max(1, math.ceil(len(clauses) / max(1, max_shots)))
            for i in range(0, len(clauses), group):
                candidates.append("，".join(clauses[i : i + group]))
        else:
            candidates = [one]
    candidates = [c for c in candidates if c]
    if len(candidates) > max_shots:
        # 多出的并入最后一镜
        candidates = candidates[: max_shots - 1] + ["；".join(candidates[max_shots - 1 :])]
    seed0 = base_seed if base_seed is not None else 100001
    scenes: list[dict] = []
    for i, c in enumerate(candidates):
        scene = make_scene(c, i, seed0 + i * 1000)
        scenes.append(scene)
    return scenes


def make_scene(text: str, index: int, seed: int) -> dict:
    text = (text or "").strip()
    shot_type = ""
    camera = ""
    for st in SHOT_TYPES:
        if re.search(rf"[\[【(（]?\s*{st}[：:\]】)）]", text) or text.startswith(st):
            shot_type = st
            text = re.sub(rf"^[\[【(（]?\s*{st}[：:\]】)）]?\s*", "", text).strip()
            break
    # 台词/字幕：引号内文字或「台词：」
    subtitle = ""
    m = re.search(r"台词[：:]\s*(.+)$", text)
    if m:
        subtitle = m.group(1).strip()
    else:
        q = re.findall(r"[「“\"]([^」”\"]+)[」”\"]", text)
        if q:
            subtitle = q[0].strip()
    # 时长：按字数估算（约每秒 4 个汉字）
    n = len(text or "")
    duration_s = 4.0 if n <= 16 else 5.0 if n <= 28 else 8.0
    frames = _frames_for_duration(duration_s)
    camera = camera or CAMERA_MOVES[index % len(CAMERA_MOVES)]
    # 注意运算符优先级：只有「没从文本里识别出景别」时才按镜头序号自动分配
    if not shot_type:
        shot_type = SHOT_TYPES[index] if index < len(SHOT_TYPES) else "中景"
    title = (text[:12] + "…") if len(text) > 12 else (text or f"镜头 {index + 1}")
    return {
        "id": uuid.uuid4().hex[:8],
        "index": index,
        "title": title,
        "zh": text,
        "prompt": text,
        "shot_type": shot_type,
        "camera": camera,
        "subtitle": subtitle,
        "duration_s": duration_s,
        "frames": frames,
        "seed": int(seed),
        "status": "pending",  # pending / image_done / done / failed
        "image_path": "",
        "video_path": "",
        "image_seed": int(seed),
        "video_seed": int(seed),
        "error": "",
        "image_job_id": "",
        "video_job_id": "",
        "rerolls": 0,
    }


def reindex(scenes: list[dict]) -> list[dict]:
    for i, s in enumerate(scenes):
        s["index"] = i
    return scenes


# ============================================================
# 提示词组装（含 Ref2VA / FL2VA 结构）
# ============================================================
def compose_image_prompt(scene: dict, project: dict) -> str:
    parts: list[str] = []
    ch = project.get("character") or {}
    if ch.get("prompt_en"):
        parts.append(ch["prompt_en"])
    elif ch.get("appearance"):
        parts.append(ch["appearance"])
    base = (scene.get("prompt") or scene.get("zh") or "").strip()
    if base:
        parts.append(base)
    if scene.get("shot_type"):
        parts.append(f"{scene['shot_type']}镜头")
    if scene.get("camera"):
        parts.append(scene["camera"])
    if project.get("style_prompt"):
        parts.append(project["style_prompt"])
    return "，".join(p for p in parts if p)


def build_ref2va_prompt(
    *,
    subject_definition: str,
    summary: str,
    retention: str,
    detailed_description: str,
    soundscape: str = "natural ambient sound",
    music: str = "N/A",
) -> str:
    """Ref2VA 六段式提示词（WanGP prompt_enhancer.py 结构）。"""
    return (
        "subject_definitions:\n"
        f"{subject_definition.strip()}\n\n"
        "summary:\n"
        f"{summary.strip()}\n\n"
        "retention_analysis:\n"
        f"{retention.strip()}\n\n"
        "detailed_description:\n"
        f"{detailed_description.strip()}\n\n"
        "overall_soundscape: "
        f"{soundscape.strip() or 'natural ambient sound'}\n\n"
        "non_diegetic_music: "
        f"{music.strip() or 'N/A'}"
    )


def build_fl2va_prompt(*, description: str, soundscape: str = "natural ambient sound", music: str = "N/A") -> str:
    """FL2VA 三段式提示词：首帧锚定 + 镜头描述 + 声音。"""
    desc = description.strip()
    if "belongs to [Shot 1]" not in desc:
        desc = "<Picture 1> belongs to [Shot 1] at 0.00 seconds. [Shot 1] " + desc
    return f"{desc}\n\noverall_soundscape: {soundscape.strip() or 'natural ambient sound'}\n\nnon_diegetic_music: {music.strip() or 'N/A'}"


def _en(text: str) -> str:
    """把中文镜头描述尽量转英文（本地词典，翻不出的保留中文）。"""
    t = (text or "").strip()
    if not t:
        return ""
    if not re.search(r"[\u4e00-\u9fff]", t):
        return t
    return str(prompt_tools.zh_to_en(t, online=False).get("text") or t)


def build_video_prompt(scene: dict, project: dict, model_type: str | None = None) -> str:
    """按模型类型生成 WanGP 视频提示词：Ref2VA（有角色参考图）/ FL2VA。"""
    vcfg = project.get("video") or {}
    mt = (model_type or vcfg.get("model_type") or "minimax_h3_fl2va_pruned").lower()
    ch = project.get("character") or {}
    desc_en = _en(scene.get("prompt") or scene.get("zh") or "")
    shot_type = scene.get("shot_type", "")
    camera = scene.get("camera", "")
    # v4.2.0：一键漫剧分镜会在镜头上写入英文运镜描述（camera_motion_en）；老工程没有则沿用 camera
    camera_desc = scene.get("camera_motion_en") or camera or "slow push-in"
    sound = "natural ambient sound"
    music = "N/A"
    if scene.get("subtitle"):
        sound = f"dialogue: <d>[Chinese] {scene['subtitle']}</d>; ambience around"
    if is_ref2va_model(mt):
        subject = ch.get("subject_definition") or (
            f"<Subject 1> is {ch.get('prompt_en') or _en(ch.get('name', 'the main character')) or 'the main character'} from <Picture 1>."
            if ch.get("ref_image_path") or ch.get("prompt_en")
            else "<Subject 1> is the main character of the story, preserving consistent identity and costume."
        )
        summary = f"[reference generation] {_en(project.get('title', 'A short film')) or 'A short film'} — one shot in a multi-shot sequence; keep <Subject 1> consistent with the character reference."
        retention = "<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hairstyle and costume are retained; the new scene action, camera and environment are generated."
        dd = f"{shot_type} shot, {desc_en}. Camera: {camera_desc}. Single continuous shot, consistent lighting and style with the previous shots."
        return build_ref2va_prompt(subject_definition=subject, summary=summary, retention=retention, detailed_description=dd, soundscape=sound, music=music)
    # FL2VA（首帧图生视频）
    dd = f"{shot_type} shot, {desc_en}. Camera: {camera_desc}. The first frame is anchored to <Picture 1>; keep motion natural and identity consistent."
    return build_fl2va_prompt(description=dd, soundscape=sound, music=music)


def validate_ref2va_sections(text: str) -> bool:
    keys = ["subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:"]
    return all(k in (text or "") for k in keys)


# ============================================================
# 工程存储
# ============================================================
def new_project(*, title: str = "未命名短片", script: str = "", style_id: str = "cinematic", aspect: str = "16:9", character: dict | None = None, max_shots: int = 8, video: dict | None = None) -> dict:
    base_seed = 100001
    scenes = split_script(script, max_shots=max_shots, base_seed=base_seed)
    now = time.time()
    proj: dict[str, Any] = {
        "schema": SCHEMA,
        "id": uuid.uuid4().hex[:10],
        "title": (title or "未命名短片").strip(),
        "script": script,
        "style_id": style_id or "cinematic",
        "style_prompt": "",
        "aspect": aspect or "16:9",
        "base_seed": base_seed,
        "negative": "",
        "character": {
            "name": (character or {}).get("name", ""),
            "prompt_en": (character or {}).get("prompt_en", ""),
            "appearance": (character or {}).get("appearance", ""),
            "subject_definition": (character or {}).get("subject_definition", ""),
            "ref_image_path": (character or {}).get("ref_image_path", ""),
        },
        "loras": [],
        "activated_loras": [],  # v4.3.0：WanGP 视频 LoRA（字段名 activated_loras，默认目录 loras/minimax_h3/）
        "wildcard_mode": "off",
        "wildcard_vars": {},
        "video": {
            "model_type": "minimax_h3_fl2va_pruned",
            "resolution": "832x480",
            "steps": 8,
            "fps": 24,
            "low_vram": False,
            "profile": "4",
            "smart_inputs_chunker": "auto",
            "draft_preview": False,
            **(video or {}),
        },
        "output": {
            "transition": "fade",
            "transition_duration": 0.5,
            "bgm_path": "",
            "bgm_volume": 0.25,
            "burn_subtitles": True,
            "resolution": "832x480",
            "voice_path": "",
            "loudnorm": False,
        },
        "scenes": scenes,
        "assemble": {"status": "none", "output_path": "", "srt_path": "", "playlist_path": "", "commands": [], "playlist": [], "note": "", "error": ""},
        "status": "draft",  # draft / running / paused / done / failed
        "logs": [],
        "created_at": now,
        "updated_at": now,
        "unverified": True,
    }
    return proj


class StoryboardStore:
    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir) / "storyboards"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, pid: str) -> Path:
        pid = re.sub(r"[^a-zA-Z0-9_-]", "", pid or "")
        if not pid:
            raise ValueError("工程 id 不合法")
        return self.dir / f"{pid}.json"

    def save(self, project: dict) -> dict:
        project["updated_at"] = time.time()
        p = self._path(project["id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        return project

    def load(self, pid: str) -> dict | None:
        try:
            p = self._path(pid)
        except ValueError:
            # 非法 id（如 ".." / "!!!"）：当作不存在，由 API 返回 404，不再抛 500
            return None
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                scenes = obj.get("scenes") or []
                out.append(
                    {
                        "id": obj.get("id"),
                        "title": obj.get("title"),
                        "status": obj.get("status"),
                        "scene_count": len(scenes),
                        "done_count": sum(1 for s in scenes if s.get("status") == "done"),
                        "updated_at": obj.get("updated_at"),
                        "assemble_status": (obj.get("assemble") or {}).get("status", "none"),
                        "output_path": (obj.get("assemble") or {}).get("output_path", ""),
                    }
                )
            except Exception:
                continue
        return out

    def delete(self, pid: str) -> bool:
        try:
            p = self._path(pid)
        except ValueError:
            return False
        if p.exists():
            p.unlink()
            return True
        return False

    def export(self, pid: str) -> dict | None:
        proj = self.load(pid)
        if not proj:
            return None
        return {"schema": SCHEMA, "exported_at": time.time(), "note": "工程文件：可在新项目导入或手动归档（不包含图片/视频本体，只记录路径与参数）", "project": proj}


# ============================================================
# ffmpeg 合成
# ============================================================
def find_ffmpeg(config=None) -> str:
    if config is not None:
        explicit = config.get("paths.ffmpeg", "") or ""
        if explicit and Path(explicit).exists():
            return str(explicit)
    return shutil.which("ffmpeg") or ""


def _ff_escape(p: str) -> str:
    # filter 里的路径：反斜杠转正斜杠，转义冒号与单引号
    s = str(p).replace("\\", "/")
    s = s.replace(":", "\\:").replace("'", "\\'")
    return s


def timeline(scenes: list[dict], transition_s: float = 0.0) -> list[dict]:
    """计算每个镜头在成片里的起点（xfade 重叠会让每段提前 transition_s 开始）。"""
    out = []
    t = 0.0
    for i, s in enumerate(scenes):
        dur = float(s.get("duration_s") or 5.0)
        if i == 0:
            start = 0.0
        else:
            start = max(0.0, t - transition_s)
        out.append({"start": round(start, 3), "duration": round(dur, 3), "end": round(start + dur, 3)})
        t = start + dur
    return out


def write_srt(scenes: list[dict], srt_path: str | Path, *, transition_s: float = 0.0) -> Path:
    tl = timeline(scenes, transition_s)
    lines: list[str] = []
    idx = 1
    for s, tm in zip(scenes, tl):
        text = (s.get("subtitle") or "").strip()
        if not text:
            continue
        start = max(0.0, tm["start"])
        end = max(start + 0.5, tm["end"] - transition_s / 2)
        lines.append(f"{idx}\n{_srt_ts(start)} --> {_srt_ts(end)}\n{text}\n")
        idx += 1
    p = Path(srt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_playlist(scenes: list[dict], playlist_path: str | Path) -> Path:
    """写 .m3u 播放列表（所有视频都在时，任何播放器可直接按序播放）。"""
    p = Path(playlist_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#EXTM3U"]
    for s in scenes:
        vp = s.get("video_path") or ""
        if not vp:
            continue
        dur = float(s.get("duration_s") or 5.0)
        lines.append(f"#EXTINF:{int(round(dur * max(1, int(s.get('fps') or 24))))},{s.get('title') or ''}")
        lines.append(str(vp))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def build_concat_command(
    ffmpeg_bin: str,
    scenes: list[dict],
    out_path: str | Path,
    *,
    transition: str = "fade",
    transition_duration: float = 0.5,
    bgm_path: str = "",
    bgm_volume: float = 0.25,
    srt_path: str = "",
    resolution: str = "832x480",
    fps: int = 24,
    crf: int = 18,
    voice_path: str = "",
    loudnorm: bool = False,
) -> list[str]:
    """构造一条 ffmpeg 命令（filter_complex 链：归一化 → xfade 转场或 concat → 字幕 → BGM 混音）。"""
    clips = [s for s in scenes if s.get("video_path")]
    if not clips:
        raise ValueError("没有可拼接的视频片段")
    n = len(clips)
    try:
        W, H = [int(x) for x in str(resolution).lower().split("x")[:2]]
    except Exception:
        W, H = 832, 480
    cmd: list[str] = [ffmpeg_bin, "-y"]
    for c in clips:
        cmd += ["-i", str(c["video_path"])]
    bgm_idx = None
    if bgm_path:
        bgm_idx = n
        cmd += ["-stream_loop", "-1", "-i", str(bgm_path)]
    voice_idx = None
    if voice_path:
        voice_idx = n + (1 if bgm_idx is not None else 0)
        cmd += ["-i", str(voice_path)]

    durations = [float(c.get("duration_s") or (int(c.get("frames") or 124) / float(c.get("fps") or fps))) for c in clips]
    use_xfade = transition and transition != "none" and n > 1 and min(durations) > transition_duration * 1.5
    td = float(transition_duration) if use_xfade else 0.0

    f: list[str] = []
    for i, c in enumerate(clips):
        f.append(
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={int(fps)},format=yuv420p[v{i}]"
        )
        f.append(f"[{i}:a]aresample=async=1:first_pts=0,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a{i}]")

    if n == 1:
        v_last, a_last = "v0", "a0"
    elif use_xfade:
        # 视频：xfade 链（offset 累计：前一镜头结束时间 - 转场时长）
        cur_v = "v0"
        cur_a = "a0"
        acc = durations[0]
        for i in range(1, n):
            offset = max(0.01, acc - td)
            f.append(f"[{cur_v}][v{i}]xfade=transition=fade:duration={td}:offset={offset:.3f}[xv{i}]")
            f.append(f"[{cur_a}][a{i}]acrossfade=d={td}[xa{i}]")
            cur_v, cur_a = f"xv{i}", f"xa{i}"
            acc = acc + durations[i] - td
        v_last, a_last = cur_v, cur_a
    else:
        inputs = "".join(f"[v{i}][a{i}]" for i in range(n))
        f.append(f"{inputs}concat=n={n}:v=1:a=1[vcat][acat]")
        v_last, a_last = "vcat", "acat"

    # 字幕烧录（libass subtitles 滤镜）
    if srt_path:
        style = "FontName=Microsoft YaHei,FontSize=18,PrimaryColour=&HFFFFFF,OutlineColour=&H000000,Outline=1"
        f.append(f"[{v_last}]subtitles='{_ff_escape(srt_path)}':force_style='{style}'[vsub]")
        v_last = "vsub"

    # BGM 混音 + v3.0 配音整轨 + loudnorm
    total_end = timeline(clips, td)[-1]["end"]
    mix_inputs = [f"[{a_last}]"]
    if bgm_idx is not None:
        f.append(f"[{bgm_idx}:a]volume={float(bgm_volume):.3f},atrim=0:{total_end:.3f}[bg]")
        mix_inputs.append("[bg]")
    if voice_idx is not None:
        f.append(f"[{voice_idx}:a]aresample=async=1:first_pts=0,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[avo]")
        mix_inputs.append("[avo]")
    if len(mix_inputs) > 1:
        f.append("".join(mix_inputs) + f"amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0[amixed]")
        a_last = "amixed"
    if loudnorm:
        f.append(f"[{a_last}]{LOUDNORM},aresample=48000[aout]")
        a_last = "aout"

    cmd += ["-filter_complex", ";".join(f), "-map", f"[{v_last}]", "-map", f"[{a_last}]"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path)]
    return cmd


def command_to_text(cmd: list[str]) -> str:
    def q(a: str) -> str:
        return f'"{a}"' if any(ch in a for ch in ' ;&|()[]"\'') else a

    return " ".join(q(str(a)) for a in cmd)


class FFmpegAssembler:
    def __init__(self, config=None, run_fn: Callable | None = None):
        self.config = config
        self.run_fn = run_fn or self._default_run

    @staticmethod
    def _default_run(cmd: list[str], timeout: float = 1800.0) -> dict:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return {"returncode": res.returncode, "stdout": (res.stdout or "")[-2000:], "stderr": (res.stderr or "")[-3000:]}
        except FileNotFoundError:
            return {"returncode": -1, "stdout": "", "stderr": "找不到 ffmpeg 可执行文件"}
        except subprocess.TimeoutExpired:
            return {"returncode": -2, "stdout": "", "stderr": "ffmpeg 超时"}

    def assemble(
        self,
        scenes: list[dict],
        out_dir: str | Path,
        *,
        title: str = "film",
        transition: str = "fade",
        transition_duration: float = 0.5,
        bgm_path: str = "",
        bgm_volume: float = 0.25,
        burn_subtitles: bool = True,
        resolution: str = "832x480",
        fps: int = 24,
        voice_path: str = "",
        loudnorm: bool = False,
    ) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", title or "film")[:24] or "film"
        srt_path = out_dir / f"{safe}.srt"
        playlist_path = out_dir / f"{safe}.m3u"
        out_path = out_dir / f"{safe}_成片.mp4"
        clips = [s for s in scenes if s.get("video_path")]
        result: dict[str, Any] = {
            "ok": False,
            "method": "degraded",
            "degraded": False,
            "output_path": "",
            "srt_path": "",
            "playlist_path": "",
            "commands": [],
            "command_text": "",
            "playlist": [c["video_path"] for c in clips],
            "note": "",
            "error": "",
            "unverified": True,
        }
        if not clips:
            result["error"] = "还没有生成任何镜头视频（每镜至少要有 image 与 video）"
            result["note"] = result["error"]
            return result
        # 字幕与播放列表总是写出（即使后续 ffmpeg 缺失）
        write_srt(scenes, srt_path, transition_s=transition_duration if (transition and transition != "none") else 0.0)
        result["srt_path"] = str(srt_path)
        write_playlist(scenes, playlist_path)
        result["playlist_path"] = str(playlist_path)
        bgm_ok = bool(bgm_path and Path(bgm_path).exists())
        bgm_warn = ""
        if bgm_path and not bgm_ok:
            bgm_warn = f"（BGM 文件不存在，已跳过混音：{bgm_path}）"
        try:
            cmd = build_concat_command(
                find_ffmpeg(self.config) or "ffmpeg",
                scenes,
                out_path,
                transition=transition,
                transition_duration=transition_duration,
                bgm_path=bgm_path if bgm_ok else "",
                bgm_volume=bgm_volume,
                srt_path=str(srt_path) if burn_subtitles else "",
                resolution=resolution,
                fps=int(fps),
                voice_path=voice_path,
                loudnorm=loudnorm,
            )
        except Exception as exc:
            result["error"] = f"构造合成命令失败：{exc}"
            result["note"] = result["error"]
            return result
        result["commands"] = [cmd]
        result["command_text"] = command_to_text(cmd)
        ff = find_ffmpeg(self.config)
        if not ff:
            result.update(
                degraded=True,
                method="degraded",
                ok=False,
                note="系统未找到 ffmpeg：已降级为输出可复制的合成命令 + 播放列表（.m3u）+ 字幕（.srt）。安装 ffmpeg 后重跑，或手动复制命令执行。" + bgm_warn,
            )
            return result
        # 用真实路径替换命令里的 "ffmpeg" 占位
        run_cmd = [ff] + cmd[1:]
        result["command_text"] = command_to_text(run_cmd)
        result["commands"] = [run_cmd]
        run = self.run_fn(run_cmd)
        if run.get("returncode") == 0 and out_path.exists() and out_path.stat().st_size > 0:
            result.update(ok=True, method="ffmpeg", output_path=str(out_path), note="ffmpeg 合成完成（真实执行）" + bgm_warn)
        else:
            result.update(ok=False, method="ffmpeg", error=f"ffmpeg 退出码 {run.get('returncode')}：{(run.get('stderr') or '')[-500:]}", note="ffmpeg 合成失败，命令已保留可手动排查" + bgm_warn)
        return result


# ============================================================
# 运行器（逐镜出图 → 出视频，断点续跑）
# ============================================================
ImageFn = Callable[[dict], Awaitable[dict]]
VideoFn = Callable[[dict], Awaitable[dict]]


class StoryboardRunner:
    def __init__(self, store: StoryboardStore, config=None, image_fn: ImageFn | None = None, video_fn: VideoFn | None = None, assembler: FFmpegAssembler | None = None):
        self.store = store
        self.config = config
        self.image_fn = image_fn
        self.video_fn = video_fn
        self.assembler = assembler or FFmpegAssembler(config)
        self.running: set[str] = set()
        self.stop_flags: set[str] = set()

    def stop(self, pid: str) -> None:
        self.stop_flags.add(pid)

    def _log(self, proj: dict, msg: str) -> None:
        proj.setdefault("logs", []).append({"ts": time.time(), "msg": msg})
        proj["logs"] = proj["logs"][-100:]

    async def run(self, pid: str, *, scene_ids: list[str] | None = None) -> dict:
        if pid in self.running:
            return {"ok": False, "error": "该工程正在运行"}
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        if not self.image_fn or not self.video_fn:
            return {"ok": False, "error": "未配置出图/出视频执行器"}
        self.running.add(pid)
        self.stop_flags.discard(pid)
        proj["status"] = "running"
        self.store.save(proj)
        failed = 0
        wc_mode = str(proj.get("wildcard_mode") or "off").strip().lower()
        wc_libs = self._wildcard_libs(proj)
        wc_vars = self._wildcard_vars(proj)
        try:
            targets = set(scene_ids) if scene_ids else None
            for sc in proj["scenes"]:
                if self.stop_flags and pid in self.stop_flags:
                    proj["status"] = "paused"
                    self._log(proj, "用户停止：已保留断点")
                    break
                if targets is not None and sc["id"] not in targets:
                    continue
                if targets is None and sc.get("status") == "done" and sc.get("image_path") and sc.get("video_path"):
                    continue  # 断点续跑：跳过已完成
                try:
                    # 1) 首帧图
                    if not sc.get("image_path") or not Path(sc["image_path"]).exists():
                        sc["status"] = "image_running"
                        sc["error"] = ""
                        self.store.save(proj)
                        img_prompt = compose_image_prompt(sc, proj)
                        if wc_mode in ("random", "sequential", "cartesian"):
                            from . import wildcards as _wc

                            try:
                                exp = _wc.expand_for_prompt(
                                    sc.get("prompt") or sc.get("zh") or "",
                                    {"mode": wc_mode, "seed": int(sc.get("image_seed") or sc.get("seed") or 0), "index": int(sc.get("index") or 0), "variables": wc_vars},
                                    libs=wc_libs,
                                )
                            except _wc.WildcardError as exc:
                                raise RuntimeError(f"通配符展开失败：{exc}")
                            if exp and exp.get("results"):
                                expanded = exp["results"][0]
                                img_prompt = compose_image_prompt({**sc, "prompt": expanded}, proj)
                                sc["wildcard_expanded"] = expanded
                                sc["wildcard_seed"] = exp["seed"]
                                self._log(proj, f"镜头 {sc['index'] + 1} 通配符展开（{wc_mode}，seed {exp['seed']}）：{expanded[:80]}")
                        req = {
                            "template_id": proj.get("style_id") or "cinematic",
                            "mode": "txt2img",
                            "prompt": img_prompt,
                            "aspect": proj.get("aspect") or "16:9",
                            "seed": int(sc.get("image_seed") or sc.get("seed") or 0),
                            "loras": proj.get("loras") or [],
                        }
                        if proj.get("negative"):
                            req["negative"] = proj["negative"]
                        res = await self.image_fn(req)
                        if not res.get("ok"):
                            raise RuntimeError(res.get("error") or "出图失败")
                        sc["image_path"] = res.get("path") or ""
                        sc["image_job_id"] = res.get("job_id", "")
                        sc["status"] = "image_done"
                        self._log(proj, f"镜头 {sc['index'] + 1} 首帧完成：{Path(sc['image_path']).name}")
                        self.store.save(proj)
                    # 2) 图生视频
                    if not sc.get("video_path") or not Path(sc["video_path"]).exists():
                        sc["status"] = "video_running"
                        self.store.save(proj)
                        img_p = Path(sc["image_path"])
                        image_b64 = "data:image/png;base64," + base64.b64encode(img_p.read_bytes()).decode()
                        vcfg = proj.get("video") or {}
                        req = {
                            "mode": "i2v",
                            "image_b64": image_b64,
                            "prompt": build_video_prompt(sc, proj),
                            "resolution": vcfg.get("resolution") or "832x480",
                            "frames": int(sc.get("frames") or 124),
                            "steps": int(vcfg.get("steps") or 8),
                            "fps": int(vcfg.get("fps") or 24),
                            "seed": int(sc.get("video_seed") or sc.get("seed") or 0),
                            "model_type": vcfg.get("model_type") or "minimax_h3_fl2va_pruned",
                            "low_vram": bool(vcfg.get("low_vram", False)),
                            "profile": vcfg.get("profile") or "4",
                            "smart_inputs_chunker": vcfg.get("smart_inputs_chunker", "auto"),
                            "draft_preview": bool(vcfg.get("draft_preview", False)),
                            "activated_loras": proj.get("activated_loras") or [],
                            "timeout": 3600,
                        }
                        if is_fasth3_omni_model(str(req["model_type"])):
                            # FastH3-Omni pruned 固定 8 步蒸馏，步数写死 8
                            req["steps"] = FASTH3_OMNI_FIXED_STEPS
                        ch = proj.get("character") or {}
                        ref = ch.get("ref_image_path") or ""
                        if is_ref2va_model(str(req["model_type"])) and ref and Path(ref).exists():
                            req["ref_images_b64"] = ["data:image/png;base64," + base64.b64encode(Path(ref).read_bytes()).decode()]
                            req["video_prompt_type"] = "I"
                        res = await self.video_fn(req)
                        if not res.get("ok"):
                            raise RuntimeError(res.get("error") or "出视频失败")
                        sc["video_path"] = res.get("path") or ""
                        sc["video_job_id"] = res.get("job_id", "")
                        sc["status"] = "done"
                        sc["error"] = ""
                        self._log(proj, f"镜头 {sc['index'] + 1} 视频完成：{Path(sc['video_path']).name}")
                        self.store.save(proj)
                except Exception as exc:
                    sc["status"] = "failed"
                    sc["error"] = str(exc)
                    failed += 1
                    self._log(proj, f"镜头 {sc['index'] + 1} 失败：{exc}")
                    self.store.save(proj)
                    break  # 遇到失败先停，保留断点，修好后可续跑
            else:
                pass
            all_done = all(s.get("status") == "done" for s in proj["scenes"])
            if proj["status"] == "running":
                proj["status"] = "done" if all_done else "paused"
            self.store.save(proj)
            return {"ok": failed == 0, "status": proj["status"], "failed": failed, "project": proj}
        finally:
            self.running.discard(pid)
            self.stop_flags.discard(pid)

    def _wildcard_libs(self, proj: dict) -> dict[str, list[str]]:
        """通配符词库：配置文件目录 + 数据目录/wildcards + 项目内置词库（项目优先）。"""
        from . import wildcards as _wc

        libs: dict[str, list[str]] = {}
        if self.config is not None:
            try:
                custom = str(self.config.get("wildcards.dir", "") or "")
                libs.update(_wc.load_libs_dir(custom))
                libs.update(_wc.load_libs_dir(Path(self.config.data_dir) / "wildcards"))
            except Exception:
                pass
        for k, v in (proj.get("wildcards") or {}).items():
            if isinstance(v, list) and v:
                libs[str(k)] = [str(x) for x in v]
        return libs

    @staticmethod
    def _wildcard_vars(proj: dict) -> dict:
        ch = proj.get("character") or {}
        variables: dict = {"角色": ch.get("name") or "主角", "风格": proj.get("style_id") or "cinematic"}
        for k, v in (proj.get("wildcard_vars") or {}).items():
            if str(k).strip():
                variables[str(k)] = v
        return variables

    async def reroll_scene(self, pid: str, scene_id: str, *, seed_delta: int = 997) -> dict:
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        sc = next((s for s in proj["scenes"] if s["id"] == scene_id), None)
        if not sc:
            return {"ok": False, "error": "找不到镜头"}
        sc["image_seed"] = int(sc.get("image_seed") or sc.get("seed") or 0) + seed_delta
        sc["video_seed"] = int(sc.get("video_seed") or sc.get("seed") or 0) + seed_delta
        sc["rerolls"] = int(sc.get("rerolls") or 0) + 1
        sc["image_path"] = ""
        sc["video_path"] = ""
        sc["status"] = "pending"
        sc["error"] = ""
        self._log(proj, f"镜头 {sc['index'] + 1} 重抽（第 {sc['rerolls']} 次）")
        self.store.save(proj)
        return await self.run(pid, scene_ids=[scene_id])

    def reorder(self, pid: str, order: list[str]) -> dict:
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        by_id = {s["id"]: s for s in proj["scenes"]}
        if sorted(order) != sorted(by_id.keys()):
            return {"ok": False, "error": "排序列表与镜头不匹配"}
        proj["scenes"] = reindex([by_id[i] for i in order])
        self._log(proj, "已调整镜头顺序")
        self.store.save(proj)
        return {"ok": True, "project": proj}

    def update_scene(self, pid: str, scene_id: str, patch: dict) -> dict:
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        sc = next((s for s in proj["scenes"] if s["id"] == scene_id), None)
        if not sc:
            return {"ok": False, "error": "找不到镜头"}
        for k in ("prompt", "subtitle", "shot_type", "camera", "title"):
            if k in patch and patch[k] is not None:
                sc[k] = str(patch[k])
        if "duration_s" in patch and patch["duration_s"] is not None:
            try:
                d = max(1.0, min(15.0, float(patch["duration_s"])))
                sc["duration_s"] = d
                sc["frames"] = _frames_for_duration(d)
            except Exception:
                pass
        if "frames" in patch and patch["frames"] is not None:
            try:
                sc["frames"] = max(17, int(patch["frames"]))
                sc["duration_s"] = round(sc["frames"] / float((proj.get("video") or {}).get("fps") or 24), 2)
            except Exception:
                pass
        if "zh" in patch and patch["zh"] is not None and "prompt" not in patch:
            sc["zh"] = str(patch["zh"])
        self.store.save(proj)
        return {"ok": True, "scene": sc, "project": proj}

    def update_project(self, pid: str, patch: dict) -> dict:
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        for k in ("title", "style_id", "style_prompt", "aspect", "negative"):
            if k in patch and patch[k] is not None:
                proj[k] = patch[k]
        if "wildcard_mode" in patch and patch["wildcard_mode"] is not None:
            m = str(patch["wildcard_mode"]).strip().lower()
            proj["wildcard_mode"] = m if m in ("off", "random", "sequential", "cartesian") else "off"
        if "wildcard_vars" in patch and isinstance(patch["wildcard_vars"], dict):
            proj["wildcard_vars"] = {str(k)[:40]: (v if isinstance(v, list) else str(v)) for k, v in patch["wildcard_vars"].items() if str(k).strip()}
        if "wildcards" in patch and isinstance(patch["wildcards"], dict):
            wc: dict[str, list[str]] = {}
            for k, v in patch["wildcards"].items():
                key = str(k).strip()[:40]
                if not key:
                    continue
                vals = [str(x).strip() for x in (v if isinstance(v, list) else str(v).splitlines()) if str(x).strip()]
                if vals:
                    wc[key] = vals[:500]
            proj["wildcards"] = wc
        if "character" in patch and isinstance(patch["character"], dict):
            ch = dict(proj.get("character") or {})
            ch.update({k: patch["character"].get(k, ch.get(k, "")) for k in ("name", "prompt_en", "appearance", "subject_definition", "ref_image_path")})
            proj["character"] = ch
        if "video" in patch and isinstance(patch["video"], dict):
            vc = dict(proj.get("video") or {})
            vc.update(patch["video"])
            if is_fasth3_omni_model(vc.get("model_type")):
                vc["steps"] = FASTH3_OMNI_FIXED_STEPS
                vc["steps_locked"] = True
            proj["video"] = vc
        if "output" in patch and isinstance(patch["output"], dict):
            oc = dict(proj.get("output") or {})
            oc.update(patch["output"])
            proj["output"] = oc
        if "loras" in patch and isinstance(patch["loras"], list):
            proj["loras"] = patch["loras"]
        if "activated_loras" in patch and isinstance(patch["activated_loras"], list):
            proj["activated_loras"] = patch["activated_loras"]
        if "base_seed" in patch:
            try:
                proj["base_seed"] = int(patch["base_seed"])
            except Exception:
                pass
        self.store.save(proj)
        return {"ok": True, "project": proj}

    def assemble(self, pid: str, *, out_root: str | Path | None = None) -> dict:
        proj = self.store.load(pid)
        if not proj:
            return {"ok": False, "error": "找不到工程"}
        oc = proj.get("output") or {}
        vc = proj.get("video") or {}
        if out_root is None:
            if self.config is not None:
                out_root = Path(self.config.output_dir) / time.strftime("%Y-%m-%d") / "storyboard"
            else:
                out_root = self.store.dir / "output"
        out_dir = Path(out_root) / proj["id"]
        res = self.assembler.assemble(
            proj["scenes"],
            out_dir,
            title=proj.get("title") or "film",
            transition=oc.get("transition", "fade"),
            transition_duration=float(oc.get("transition_duration", 0.5)),
            bgm_path=oc.get("bgm_path", "") or "",
            bgm_volume=float(oc.get("bgm_volume", 0.25)),
            burn_subtitles=bool(oc.get("burn_subtitles", True)),
            resolution=oc.get("resolution") or vc.get("resolution") or "832x480",
            fps=int(vc.get("fps") or 24),
            voice_path=str(oc.get("voice_path") or ""),
            loudnorm=bool(oc.get("loudnorm", False)),
        )
        proj["assemble"] = {
            "status": "done" if res["ok"] else ("degraded" if res.get("degraded") else "failed"),
            "output_path": res.get("output_path", ""),
            "srt_path": res.get("srt_path", ""),
            "playlist_path": res.get("playlist_path", ""),
            "commands": [command_to_text(c) if isinstance(c, list) else str(c) for c in (res.get("commands") or [])],
            "playlist": res.get("playlist", []),
            "note": res.get("note", ""),
            "error": res.get("error", ""),
            "method": res.get("method"),
            "updated_at": time.time(),
            "unverified": True,
        }
        self._log(proj, "成片合成：" + ("成功" if res["ok"] else ("已降级（无 ffmpeg）" if res.get("degraded") else "失败")))
        self.store.save(proj)
        return {"ok": res["ok"], "degraded": res.get("degraded", False), "assemble": proj["assemble"], "project": proj}
