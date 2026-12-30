"""一键模板（v4.2.0）：首帧抄运镜 + 漫剧分镜。

面向已验证的 Windows RTX 5070 8GB 组合：
- 生图：`flux3-image-klein-int8`（现有模板引擎，按模型文件名自动识别 flux3 家族）
- 生视频：`minimax_h3_fasth3_omni`（Ref2VA 系：`image_refs` + `video_prompt_type="I"`）+ `profile 4`

两块内容：
1) 运镜模板（8 个）：选一张首帧图 + 一张运镜卡片 → 组装 Ref2VA 六段式提示词 → 交给**现有**
   `jobs.submit_video`（仍然走 GpuMutex 显存互斥、`is_ref2va` 判定、OOM 重试，不绕过任何现有路径）。
2) 漫剧分镜模板（4 个，9:16 竖屏）：人物 / 风格一致性锁前缀 + 台词节拍 + 每镜运镜配对（引用第 1 部分的
   运镜 preset id）+ 推荐 BGM 情绪与字幕样式 → 直接展开成**现有** `storyboard.py` 的工程，可一键开始逐镜生成。

诚实说明：运镜模板通过结构化提示词 + `image_refs` 在 FastH3-Omni 上引导镜头运动；
真正的骨架 / 光流级视频到视频（V2V）动作迁移需要额外的 V2V 权重，本仓库不打包也不下载。
"""
from __future__ import annotations

import base64
import binascii
import copy
import re
from pathlib import Path

from . import storyboard
from .wangp_client import (
    FASTH3_OMNI_FIXED_STEPS,
    FASTH3_OMNI_STEPS_NOTE,
    build_settings,
    is_ref2va_model,
    wangp_lora_subdir,
)
from .wangp_features import normalize_profile

ONECLICK_SCHEMA = "lowvram-oneclick/4.2"
FASTH3_OMNI_MODEL = "minimax_h3_fasth3_omni"
DEFAULT_RESOLUTION = "832x480"
# v4.3.0（2026-12-30 真机实测 #105）：FastH3-Omni pruned 是固定 8 步蒸馏（16 步实测 denoising 仍 8/8，
# 中间帧与 8 步逐字节相同），步数写死 8，不再暴露无效的假步数选项。
DEFAULT_STEPS = FASTH3_OMNI_FIXED_STEPS
STEPS_LOCKED = True
STEPS_NOTE = FASTH3_OMNI_STEPS_NOTE
DEFAULT_FPS = 24
DEFAULT_PROFILE = "4"
DEFAULT_DURATION_S = 5.0
MAX_IMAGE_BYTES = 25 * 1024 * 1024  # 首帧图上限 25MB
# 真机：LoRA 必须放 loras/minimax_h3/ 子目录，settings 字段名 activated_loras（不是 loras）
LORA_SUBDIR = wangp_lora_subdir(FASTH3_OMNI_MODEL) or "minimax_h3"
LORA_FOLDER = f"loras/{LORA_SUBDIR}/"
LORA_SETTINGS_FIELD = "activated_loras"

INTENSITY_CHOICES = ("subtle", "medium", "strong")
INTENSITY_LABELS = {
    "subtle": {"zh": "轻柔", "en": "subtle"},
    "medium": {"zh": "适中", "en": "medium"},
    "strong": {"zh": "强烈", "en": "strong"},
}

HONEST_NOTE = (
    "运镜模板通过结构化提示词（Ref2VA 六段式）+ image_refs 在 FastH3-Omni 上引导镜头运动；"
    "真正的骨架/光流级视频到视频（V2V）动作迁移需要额外的 V2V 权重，本仓库不打包也不下载。"
)
COMIC_HONEST_NOTE = (
    "漫剧分镜直接复用现有 storyboard.py 流程：逐镜 ComfyUI 出首帧图 → WanGP FastH3-Omni 图生视频 → ffmpeg 合成。"
    "BGM 情绪与字幕样式是随工程保存的「建议」，当前内置烧录用默认白字黑描边样式；"
    "真实 GPU 路径未在沙盒实测，等本机实测。"
)


class OneClickError(ValueError):
    """一键模板参数 / 输入错误（HTTP 400）。"""


class PathBlockedError(OneClickError, PermissionError):
    """首帧图路径越界 / 路径穿越（HTTP 403）。"""


# ============================================================
# 运镜模板（8 个）
# ============================================================
def _im(subtle_zh: str, medium_zh: str, strong_zh: str, subtle_en: str, medium_en: str, strong_en: str) -> dict:
    """每个运镜 preset 的三档强度修饰（zh 给界面，en 给提示词）。"""
    return {
        "subtle": {"zh": subtle_zh, "en": subtle_en},
        "medium": {"zh": medium_zh, "en": medium_en},
        "strong": {"zh": strong_zh, "en": strong_en},
    }


CAMERA_MOVE_PRESETS: list[dict] = [
    {
        "id": "slow_dolly_in",
        "name": "缓慢推近",
        "icon": "🎯",
        "description": "镜头平稳向前推进，逐步收紧画面、聚焦主体，适合开场与情绪升温。",
        "motion_prompt_en": (
            "slow dolly-in: the camera glides smoothly forward toward the subject, gradually tightening "
            "the framing while keeping natural perspective and steady focus on the subject"
        ),
        "motion_prompt_zh": "镜头平稳缓慢向前推进，逐步收紧画面、聚焦主体，透视自然",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "subtle",
        "intensity_modifiers": _im(
            "极缓慢地向前推近，位移很小、节奏克制",
            "稳定地向前推近，主体逐渐占据画面中心",
            "明显向前推进，画面收紧感强、压迫感强",
            "very slow gentle push-in with a small forward travel and restrained pacing",
            "steady forward push-in, the subject gradually fills the frame",
            "pronounced forward push-in with strong tightening of the frame",
        ),
    },
    {
        "id": "cinematic_pull_out",
        "name": "电影拉远",
        "icon": "🎬",
        "description": "从主体缓慢后拉，露出环境与空间关系，制造收束感或落幕感。",
        "motion_prompt_en": (
            "cinematic pull-out: the camera slowly dollies backward away from the subject, gradually "
            "revealing the surrounding environment and spatial relationship"
        ),
        "motion_prompt_zh": "镜头从主体缓慢后拉，逐渐露出周围环境与空间关系，有落幕感",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "medium",
        "intensity_modifiers": _im(
            "很慢地后拉，环境只露出一点点",
            "平稳后拉，主体与环境保持平衡",
            "大幅后拉，快速交代宏大环境",
            "very slow pull-back revealing only a hint of the environment",
            "steady pull-back balancing the subject and the environment",
            "wide, rapid pull-back revealing a grand surrounding environment",
        ),
    },
    {
        "id": "horizontal_pan_truck",
        "name": "左右摇移",
        "icon": "↔️",
        "description": "镜头水平横移 / 摇移，带出环境纵深与前后景层次。",
        "motion_prompt_en": (
            "horizontal pan and truck: the camera moves smoothly sideways across the scene, revealing "
            "parallax and depth between foreground and background"
        ),
        "motion_prompt_zh": "镜头水平横移/摇移，带出前后景视差与环境纵深",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "medium",
        "intensity_modifiers": _im(
            "轻缓横移，几乎不易察觉",
            "匀速横移，清楚带出环境层次",
            "快速大幅横移，动感强",
            "slow subtle sideways drift, barely perceptible",
            "steady sideways truck clearly revealing scene layers",
            "fast wide sideways sweep with strong dynamism",
        ),
    },
    {
        "id": "orbit_arc",
        "name": "360° 环绕",
        "icon": "🌀",
        "description": "镜头绕主体做弧形环绕，展示主体立体感与周围环境（5 秒短镜头只走 90–180° 弧线，避免 8GB 长镜头失真）。",
        "motion_prompt_en": (
            "orbit arc: the camera arcs smoothly around the subject along a semicircular orbit, keeping "
            "the subject centered while background parallax reveals its three-dimensional form"
        ),
        "motion_prompt_zh": "镜头沿半圆弧线绕主体环绕，主体保持居中，背景视差展现立体感",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "medium",
        "intensity_modifiers": _im(
            "小角度弧线环绕，约 45–90°",
            "约 90–180° 的平稳弧线环绕",
            "大角度快速环绕，接近半圈以上",
            "small arc orbit of about 45 to 90 degrees",
            "steady semicircular arc orbit of about 90 to 180 degrees",
            "wide, fast orbit sweep covering more than half a circle",
        ),
    },
    {
        "id": "crane_rise_reveal",
        "name": "俯拍升起",
        "icon": "🚁",
        "description": "镜头从低处 / 俯角逐渐升起，像摇臂或无人机一样揭示大场景。",
        "motion_prompt_en": (
            "crane rise reveal: the camera starts low and rises smoothly upward like a crane or drone, "
            "tilting down to reveal the wider scene and scale"
        ),
        "motion_prompt_zh": "镜头从低处平稳升起，像摇臂/无人机一样俯视揭示大场景与规模感",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "medium",
        "intensity_modifiers": _im(
            "缓缓升高一点，柔和揭示环境",
            "稳定升起并俯拍，清楚交代场景",
            "快速大幅升起，俯瞰全景",
            "slow gentle rise revealing the environment softly",
            "steady rise and tilt-down clearly establishing the scene",
            "rapid high rise to a wide overhead panorama",
        ),
    },
    {
        "id": "continuous_tracking",
        "name": "一镜到底跟拍",
        "icon": "🏃",
        "description": "镜头跟随主体连续移动，主体稳定在画面中，营造沉浸式跟拍。",
        "motion_prompt_en": (
            "continuous tracking shot: the camera follows the moving subject in one uninterrupted take, "
            "keeping the subject steady in frame with natural motion blur"
        ),
        "motion_prompt_zh": "镜头一镜到底跟随移动中的主体，主体稳定在画面中，带自然运动模糊",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "medium",
        "intensity_modifiers": _im(
            "轻缓跟随，接近匀速步行速度",
            "稳定跟拍，主体始终在画面黄金位置",
            "快速跟随，运动感强、步伐紧迫",
            "gentle follow at near walking pace",
            "steady tracking with the subject held at a balanced frame position",
            "fast, urgent tracking with strong motion energy",
        ),
    },
    {
        "id": "dolly_zoom_vertigo",
        "name": "希区柯克变焦",
        "icon": "😵",
        "description": "镜头推进的同时反向变焦（或反之），背景透视急剧拉伸，制造眩晕与心理压迫。",
        "motion_prompt_en": (
            "dolly zoom (vertigo effect): the camera dollies forward while zooming out (or vice versa) "
            "to keep the subject the same size while the background perspective stretches dramatically"
        ),
        "motion_prompt_zh": "镜头推进同时反向变焦，主体大小不变、背景透视急剧拉伸，产生眩晕压迫感",
        "recommended_duration_s": 4.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "strong",
        "intensity_modifiers": _im(
            "轻微变焦推拉，背景只有细微透视变化",
            "清楚的希区柯克变焦，背景明显拉伸",
            "强烈变焦推拉，背景透视剧烈扭曲",
            "mild dolly-zoom with a subtle background perspective shift",
            "clear dolly-zoom with an obvious background stretch",
            "extreme dolly-zoom with dramatic background distortion",
        ),
    },
    {
        "id": "subtle_handheld_life",
        "name": "微手持呼吸感",
        "icon": "🤏",
        "description": "轻微手持晃动与呼吸感，增加生活气息和真实感。",
        "motion_prompt_en": (
            "subtle handheld breathing: the camera holds an intimate handheld position with gentle "
            "micro-shakes and natural breathing sway, keeping the subject in frame"
        ),
        "motion_prompt_zh": "镜头保持手持近身机位，带轻微抖动与呼吸起伏，主体在画面内",
        "recommended_duration_s": 5.0,
        "recommended_steps": DEFAULT_STEPS,
        "recommended_resolution": DEFAULT_RESOLUTION,
        "default_intensity": "subtle",
        "intensity_modifiers": _im(
            "几乎不可察觉的微抖与呼吸感",
            "自然可感的手持晃动，像真人跟拍",
            "较明显的手持晃动与呼吸起伏",
            "barely perceptible micro-shake and breathing sway",
            "natural noticeable handheld sway like a real operator",
            "pronounced handheld shake and breathing movement",
        ),
    },
]

for _p in CAMERA_MOVE_PRESETS:
    _p.setdefault("model_type", FASTH3_OMNI_MODEL)
    _p.setdefault("profile", DEFAULT_PROFILE)
    # v4.3.0：2026-12-30 真机实测已定稿（verified_real_device）——FastH3-Omni pruned 步数写死 8。
    _p.setdefault("preset_status", "verified_real_device")
    _p.setdefault("steps_status", "verified_real_device")
    _p.setdefault("steps_locked", True)
    _p.setdefault("steps_fixed", FASTH3_OMNI_FIXED_STEPS)
    _p.setdefault("preset_note", "真机实测已定稿（2026-12-30 RTX 5070 8GB）：" + STEPS_NOTE)
    _p["recommended_steps"] = FASTH3_OMNI_FIXED_STEPS

_CAMERA_BY_ID = {p["id"]: p for p in CAMERA_MOVE_PRESETS}


def list_camera_presets() -> list[dict]:
    """返回运镜 preset 的深拷贝（调用方改不到常量）。"""
    return copy.deepcopy(CAMERA_MOVE_PRESETS)


def get_camera_preset(preset_id: str) -> dict:
    pid = str(preset_id or "").strip()
    preset = _CAMERA_BY_ID.get(pid)
    if not preset:
        raise OneClickError(f"没有这个运镜模板：{pid or '（空）'}")
    return preset


def normalize_intensity(value, *, default: str = "medium") -> str:
    """把强度归一成 subtle / medium / strong；非法值抛错，None/空用默认值。"""
    if value is None or str(value).strip() == "":
        v = str(default or "medium").strip().lower()
        return v if v in INTENSITY_CHOICES else "medium"
    v = str(value).strip().lower()
    if v not in INTENSITY_CHOICES:
        raise OneClickError(f"强度只能是 {' / '.join(INTENSITY_CHOICES)}，收到：{value}")
    return v


def frames_for_duration(duration_s: float) -> int:
    """按推荐时长映射到现有成片帧数档（81 / 124 / 241 帧 @24fps）。"""
    try:
        d = float(duration_s)
    except Exception:
        d = DEFAULT_DURATION_S
    if d <= 4.2:
        return 81
    if d <= 7.5:
        return 124
    return 241


def camera_motion_line(preset: dict, intensity: str | None = None) -> str:
    """给分镜 / 提示词用的一行英文运镜描述（含强度修饰）。"""
    lvl = normalize_intensity(intensity, default=preset.get("default_intensity", "medium"))
    mod = preset["intensity_modifiers"][lvl]["en"]
    return f"{preset['motion_prompt_en']}; intensity: {mod}"


def camera_motion_line_zh(preset: dict, intensity: str | None = None) -> str:
    lvl = normalize_intensity(intensity, default=preset.get("default_intensity", "medium"))
    mod = preset["intensity_modifiers"][lvl]["zh"]
    return f"{preset['motion_prompt_zh']}（强度：{mod}）"


def build_camera_motion_prompt(
    preset: dict,
    *,
    intensity: str | None = None,
    subject: str = "",
    scene: str = "",
    extra: str = "",
    soundscape: str = "natural ambient sound",
    music: str = "N/A",
) -> str:
    """组装 FastH3-Omni（Ref2VA）六段式运镜提示词。"""
    lvl = normalize_intensity(intensity, default=preset.get("default_intensity", "medium"))
    mod = preset["intensity_modifiers"][lvl]
    subject = (subject or "").strip()
    scene = (scene or "").strip()
    extra = (extra or "").strip()

    subject_def = (
        "<Subject 1> is the main subject of the first frame <Picture 1>; preserve identity, face, "
        "hairstyle, costume, colors and background details from <Picture 1>."
    )
    if subject:
        subject_def += f" Subject description: {subject}."
    summary = (
        f"[reference generation] A single continuous camera-move shot applying the "
        f"'{preset['name']}' ({preset['id']}) camera movement driven by <Picture 1>. "
        f"Motion intensity: {lvl} ({INTENSITY_LABELS[lvl]['zh']})."
    )
    retention = (
        "<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hairstyle, costume "
        "and scene details from <Picture 1> are retained; only the camera movement changes."
    )
    parts = [
        f"[Shot 1] Camera move: {preset['motion_prompt_en']}.",
        f"Intensity: {mod['en']}.",
    ]
    if subject:
        parts.append(f"Subject: {subject}.")
    if scene:
        parts.append(f"Scene: {scene}.")
    parts.append(
        "Single continuous shot, no cuts, no scene change, no morphing; natural perspective change, "
        "motion blur and lighting consistent with <Picture 1>."
    )
    if extra:
        parts.append(f"Additional direction: {extra}")
    return storyboard.build_ref2va_prompt(
        subject_definition=subject_def,
        summary=summary,
        retention=retention,
        detailed_description=" ".join(parts),
        soundscape=soundscape or "natural ambient sound",
        music=music or "N/A",
    )


# ============================================================
# 首帧图安全校验（防路径穿越 / 越界读文件）
# ============================================================
def _resolve_roots(allowed_roots: list[str | Path] | None) -> list[Path]:
    roots: list[Path] = []
    for r in allowed_roots or []:
        try:
            roots.append(Path(r).resolve())
        except Exception:
            continue
    return roots


def validate_first_frame_path(raw_path: str, allowed_roots: list[str | Path] | None, *, must_exist: bool = True) -> Path:
    """校验首帧图路径：解析符号链接后必须落在允许目录（成品/数据/临时）内，拒绝 `..` 穿越。"""
    raw = str(raw_path or "").strip()
    if not raw:
        raise OneClickError("需要首帧图路径或上传首帧图")
    if "\x00" in raw:
        raise PathBlockedError("首帧图路径包含非法字符")
    p = Path(raw)
    if ".." in p.parts:
        raise PathBlockedError(f"首帧图路径不允许包含 .. 穿越：{raw}")
    roots = _resolve_roots(allowed_roots)
    if not roots:
        raise PathBlockedError("首帧图路径只能在成品 / 数据 / 临时目录内读取")
    try:
        target = p.resolve()
    except Exception as exc:
        raise PathBlockedError(f"首帧图路径无法解析：{exc}") from exc
    if not any(target == root or root in target.parents for root in roots):
        raise PathBlockedError(f"首帧图只能位于工作台的成品 / 数据 / 临时目录内：{raw}")
    if must_exist and not target.is_file():
        raise OneClickError(f"首帧图文件不存在：{raw}")
    return target


def _sniff_image_mime(data: bytes) -> str:
    """按魔数识别常见图片格式；不是图片直接拒绝。"""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    raise OneClickError("首帧图不是可识别的图片（支持 PNG / JPEG / WEBP / GIF / BMP）")


def _decode_image_b64(image_b64: str) -> tuple[bytes, str]:
    raw = str(image_b64 or "").strip()
    if not raw:
        raise OneClickError("首帧图内容为空")
    if raw.startswith("data:"):
        if "," not in raw:
            raise OneClickError("首帧图 data URL 格式不正确")
        head, raw = raw.split(",", 1)
        if not head.lower().startswith("data:image/"):
            raise OneClickError("首帧图必须是图片 data URL")
    compact = re.sub(r"\s+", "", raw)
    try:
        data = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise OneClickError("首帧图 base64 解码失败") from exc
    if not data:
        raise OneClickError("首帧图内容为空")
    if len(data) > MAX_IMAGE_BYTES:
        raise OneClickError(f"首帧图太大（上限 {MAX_IMAGE_BYTES // (1024 * 1024)}MB）")
    mime = _sniff_image_mime(data)
    return data, mime


def _load_first_frame(image_path: str | None, image_b64: str | None, allowed_roots: list[str | Path] | None) -> tuple[bytes, str, str]:
    """返回 (图片字节, mime, 真实路径或占位说明)。上传优先用 base64；路径优先走安全校验。"""
    if image_b64:
        data, mime = _decode_image_b64(image_b64)
        return data, mime, ""
    if image_path:
        target = validate_first_frame_path(image_path, allowed_roots)
        try:
            data = target.read_bytes()
        except OSError as exc:
            raise OneClickError(f"读取首帧图失败：{exc}") from exc
        if len(data) > MAX_IMAGE_BYTES:
            raise OneClickError(f"首帧图太大（上限 {MAX_IMAGE_BYTES // (1024 * 1024)}MB）")
        mime = _sniff_image_mime(data)
        return data, mime, str(target)
    raise OneClickError("首帧抄运镜需要一张首帧图：上传图片或填成品/数据/临时目录里的图片路径")


def _normalize_resolution(value: str | None, default: str = DEFAULT_RESOLUTION) -> str:
    res = str(value or default).strip().lower().replace("×", "x")
    m = re.fullmatch(r"(\d{2,4})x(\d{2,4})", res)
    if not m:
        raise OneClickError(f"分辨率格式应为 宽x高（例如 832x480），收到：{value}")
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64 or w > 2048 or h > 2048 or w % 8 or h % 8:
        raise OneClickError(f"分辨率需为 64–2048 之间且能被 8 整除：{res}")
    return f"{w}x{h}"


def build_camera_move_payload(
    preset_id: str,
    *,
    image_path: str | None = None,
    image_b64: str | None = None,
    allowed_roots: list[str | Path] | None = None,
    resolution: str | None = None,
    duration_s: float | None = None,
    steps: int | None = None,
    intensity: str | None = None,
    subject: str = "",
    scene: str = "",
    extra: str = "",
    seed: int | None = None,
    profile: str | None = DEFAULT_PROFILE,
    fps: int = DEFAULT_FPS,
    soundscape: str = "natural ambient sound",
    music: str = "N/A",
) -> dict:
    """把一张运镜卡片 + 首帧图组装成现有生视频任务的 payload（不改任何核心逻辑）。

    - 模型固定 `minimax_h3_fasth3_omni`（Ref2VA 系），`video_prompt_type="I"`，默认 `profile="4"`；
    - 首帧图以 data URL 放进 `image_b64`（现有 `jobs._run_video` 的 i2v 路径会写临时文件，
      `build_settings` 再把它写进 `image_refs`）；
    - 附带 `settings_preview`（由 `wangp_client.build_settings` 生成）方便界面 / 测试核对
      `image_refs` 与 `video_prompt_type="I"`。
    """
    preset = get_camera_preset(preset_id)
    lvl = normalize_intensity(intensity, default=preset["default_intensity"])
    data, mime, real_path = _load_first_frame(image_path, image_b64, allowed_roots)

    res = _normalize_resolution(resolution or preset["recommended_resolution"])
    dur = float(duration_s if duration_s not in (None, "") else preset["recommended_duration_s"])
    if dur <= 0 or dur > 15:
        raise OneClickError("时长需在 0–15 秒之间")
    frames = frames_for_duration(dur)
    # v4.3.0：FastH3-Omni pruned 步数写死 8；外部传来的 steps 一律忽略（不再产生假步数）。
    steps_requested = None
    if steps not in (None, ""):
        try:
            steps_requested = int(steps)
        except Exception as exc:
            raise OneClickError("步数必须是整数") from exc
    st = FASTH3_OMNI_FIXED_STEPS
    try:
        fps_v = max(8, min(60, int(fps or DEFAULT_FPS)))
    except Exception as exc:
        raise OneClickError("帧率必须是整数") from exc
    prof = normalize_profile(profile if profile not in (None, "") else DEFAULT_PROFILE) or DEFAULT_PROFILE
    seed_v = None
    if seed not in (None, ""):
        try:
            seed_v = int(seed)
        except Exception as exc:
            raise OneClickError("种子必须是整数") from exc

    prompt = build_camera_motion_prompt(
        preset,
        intensity=lvl,
        subject=subject,
        scene=scene,
        extra=extra,
        soundscape=soundscape,
        music=music,
    )
    data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    # 用现有 build_settings 生成真实 settings 预览（上传图在运行时是 temp/inputs/i2v_<job>.png）
    preview_path = real_path or f"<uploaded_first_frame:{preset['id']}>"
    settings_preview = build_settings(
        prompt,
        model_type=FASTH3_OMNI_MODEL,
        resolution=res,
        frames=frames,
        steps=st,
        fps=fps_v,
        image_path=preview_path,
        seed=seed_v,
        low_vram=False,
        video_prompt_type="I",
    )

    payload: dict = {
        "mode": "i2v",
        "prompt": prompt,
        "model_type": FASTH3_OMNI_MODEL,
        "resolution": res,
        "frames": frames,
        "steps": st,
        "fps": fps_v,
        "seed": seed_v,
        "low_vram": False,
        "profile": prof,
        "video_prompt_type": "I",
        "image_b64": data_url,
        "smart_inputs_chunker": "auto",
        "template_name": f"运镜·{preset['name']}",
        "style_id": "oneclick_camera",
        "settings_preview": settings_preview,
        "steps_locked": STEPS_LOCKED,
        "steps_note": STEPS_NOTE,
        "steps_requested_ignored": (steps_requested if steps_requested not in (None, FASTH3_OMNI_FIXED_STEPS) else None),
        "oneclick": {
            "schema": ONECLICK_SCHEMA,
            "kind": "camera_move",
            "preset_id": preset["id"],
            "preset_name": preset["name"],
            "intensity": lvl,
            "intensity_label": INTENSITY_LABELS[lvl]["zh"],
            "duration_s": dur,
            "resolution": res,
            "steps": st,
            "steps_locked": STEPS_LOCKED,
            "steps_note": STEPS_NOTE,
            "profile": prof,
            "model_type": FASTH3_OMNI_MODEL,
            "ref2va": is_ref2va_model(FASTH3_OMNI_MODEL),
            "preset_status": "verified_real_device",
            "lora_folder": LORA_FOLDER,
            "lora_settings_field": LORA_SETTINGS_FIELD,
            "prompt_zh": camera_motion_line_zh(preset, lvl),
            "subject": subject.strip(),
            "scene": scene.strip(),
            "extra": extra.strip(),
            "source": "upload" if not real_path else "path",
            "honest_note": HONEST_NOTE,
            "unverified": True,
        },
    }
    return payload


# ============================================================
# 漫剧分镜模板（4 个，9:16 竖屏）
# ============================================================
COMIC_PRESETS: list[dict] = [
    {
        "id": "urban_reversal",
        "name": "都市反转",
        "icon": "🏙️",
        "tagline": "打脸逆袭 · 3–4 镜",
        "description": "被轻视 / 被当众打压 → 亮出底牌 → 全场震惊 → 主角潇洒离场。适合都市爽文、短剧预告。",
        "aspect": "9:16",
        "shot_count": 4,
        "min_shots": 3,
        "max_shots": 4,
        "style_id": "cinematic",
        "default_character": "25 岁左右的都市青年，衣着利落、眼神坚定",
        "style_lock_prefix": (
            "STYLE LOCK: contemporary Chinese urban drama, cinematic teal-and-amber color grade, "
            "modern glass office tower and night neon reflections, 35mm film look, consistent lighting "
            "and color palette across every shot, vertical 9:16 composition"
        ),
        "character_lock_prefix": (
            "CHARACTER LOCK: keep the same protagonist's face, hairstyle, outfit, age and body shape "
            "identical in every shot; do not change identity or costume"
        ),
        "beats": [
            {
                "shot": 1,
                "label": "被当众轻视",
                "shot_type": "远景",
                "action_zh": "都市写字楼大厅或发布会现场，主角被众人当众轻视、推到一旁，气氛尴尬",
                "dialogue": "就凭你，也配？",
                "camera_preset": "slow_dolly_in",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 2,
                "label": "亮出底牌",
                "shot_type": "中景",
                "action_zh": "主角冷静抬眼，嘴角露出一丝笑意，举起手机或文件，屏幕亮起关键证据",
                "dialogue": "三分钟，我给你答案。",
                "camera_preset": "subtle_handheld_life",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 3,
                "label": "全场震惊",
                "shot_type": "特写",
                "action_zh": "大屏幕证据揭晓，反转打脸，周围众人震惊回头、脸色大变",
                "dialogue": "这不可能！",
                "camera_preset": "dolly_zoom_vertigo",
                "intensity": "strong",
                "duration_s": 4.0,
            },
            {
                "shot": 4,
                "label": "潇洒离场",
                "shot_type": "全景",
                "action_zh": "主角转身从容离开，镜头拉远升起，城市灯火在身后铺开",
                "dialogue": "记住，别再小看人。",
                "camera_preset": "cinematic_pull_out",
                "intensity": "medium",
                "duration_s": 5.0,
            },
        ],
        "bgm_mood": {
            "id": "urban_beat_drop",
            "name_zh": "都市律动 · 反转鼓点",
            "prompt_en": "modern urban trap beat with a tense build-up, sharp riser and a satisfying beat drop at the reveal",
            "suggested_volume": 0.25,
        },
        "subtitle_style": {
            "id": "bold_shock",
            "name_zh": "粗体冲击字幕",
            "description_zh": "白字黑描边、底部居中，关键台词放大加粗，反转句可加红色强调",
            "font_hint": "无衬线粗体 / 微软雅黑 Bold",
        },
        "suggested_hashtags": ["#都市反转", "#打脸逆袭", "#短剧"],
    },
    {
        "id": "guofeng_xianxia",
        "name": "国风仙侠",
        "icon": "⛰️",
        "tagline": "氛围感开场 · 3–4 镜",
        "description": "云海山巅 → 白衣执剑 → 掐诀灵光 → 御剑远行。适合国风氛围感开场、修仙短剧片头。",
        "aspect": "9:16",
        "shot_count": 4,
        "min_shots": 3,
        "max_shots": 4,
        "style_id": "guofeng",
        "default_character": "白衣长发仙侠剑客，衣袂飘飘，气质清冷",
        "style_lock_prefix": (
            "STYLE LOCK: Chinese xianxia fantasy, ethereal ink-wash and misty mountain atmosphere, "
            "flowing white hanfu robes, glowing spirit light, cinematic soft backlight, consistent "
            "color palette and costume across every shot, vertical 9:16 composition"
        ),
        "character_lock_prefix": (
            "CHARACTER LOCK: keep the same swordsperson's face, long hair, white hanfu costume, "
            "hair ornament and sword identical in every shot; do not change identity or costume"
        ),
        "beats": [
            {
                "shot": 1,
                "label": "云海独立",
                "shot_type": "远景",
                "action_zh": "云海翻涌的山巅，白衣剑客独立崖边，衣袂与发丝随风飘动，晨光穿云",
                "dialogue": "此地一别，已是百年。",
                "camera_preset": "crane_rise_reveal",
                "intensity": "medium",
                "duration_s": 5.0,
            },
            {
                "shot": 2,
                "label": "缓缓转身",
                "shot_type": "中景",
                "action_zh": "剑客缓缓转身，手按剑柄，长剑出鞘一寸，寒光映亮眉眼",
                "dialogue": "剑，还未冷。",
                "camera_preset": "slow_dolly_in",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 3,
                "label": "掐诀灵光",
                "shot_type": "特写",
                "action_zh": "指尖掐诀，金色灵光流转，瞳孔中映出剑光与云海",
                "dialogue": "此剑，斩尽不平。",
                "camera_preset": "orbit_arc",
                "intensity": "medium",
                "duration_s": 4.0,
            },
            {
                "shot": 4,
                "label": "御剑远去",
                "shot_type": "全景",
                "action_zh": "剑客御剑掠云而去，白衣翻飞，镜头一路跟拍远去",
                "dialogue": "后会有期。",
                "camera_preset": "continuous_tracking",
                "intensity": "medium",
                "duration_s": 5.0,
            },
        ],
        "bgm_mood": {
            "id": "guofeng_epic_guzheng",
            "name_zh": "国风空灵 · 古筝与笛",
            "prompt_en": "ethereal Chinese xianxia score, guzheng arpeggios, bamboo flute melody, deep taiko swells, misty and epic",
            "suggested_volume": 0.28,
        },
        "subtitle_style": {
            "id": "ink_vertical_luxury",
            "name_zh": "国风留白字幕",
            "description_zh": "宋体/楷体风格，白字淡墨描边，底部留白，可竖排或小字提要",
            "font_hint": "思源宋体 / 楷体",
        },
        "suggested_hashtags": ["#国风仙侠", "#氛围感", "#修仙"],
    },
    {
        "id": "campus_sweet",
        "name": "校园甜宠",
        "icon": "🌸",
        "tagline": "日常互动 · 3–4 镜",
        "description": "午后走廊 → 递水对视 → 脸红偷笑 → 并肩走过。适合校园青春、甜宠日常。",
        "aspect": "9:16",
        "shot_count": 4,
        "min_shots": 3,
        "max_shots": 4,
        "style_id": "anime",
        "default_character": "清秀的高中生，白衬衫校服，干净短发或马尾",
        "style_lock_prefix": (
            "STYLE LOCK: bright Chinese campus youth drama, warm afternoon sunlight through classroom "
            "windows, soft pastel color grade, clean anime-realistic blend, consistent lighting and "
            "school building background across every shot, vertical 9:16 composition"
        ),
        "character_lock_prefix": (
            "CHARACTER LOCK: keep the same student's face, hairstyle, white shirt school uniform and "
            "age identical in every shot; do not change identity or costume"
        ),
        "beats": [
            {
                "shot": 1,
                "label": "午后走廊",
                "shot_type": "全景",
                "action_zh": "午后校园走廊，阳光穿过窗格洒下光斑，主角抱着书本低头快步走过",
                "dialogue": "",
                "camera_preset": "subtle_handheld_life",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 2,
                "label": "递水对视",
                "shot_type": "近景",
                "action_zh": "另一人突然递来一瓶饮料，两人手指轻碰、抬头对视一愣，空气突然安静",
                "dialogue": "……给你的。",
                "camera_preset": "slow_dolly_in",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 3,
                "label": "脸红偷笑",
                "shot_type": "特写",
                "action_zh": "主角脸颊泛红，低头抱紧书本，嘴角忍不住悄悄上扬",
                "dialogue": "谁要你管。",
                "camera_preset": "subtle_handheld_life",
                "intensity": "subtle",
                "duration_s": 4.0,
            },
            {
                "shot": 4,
                "label": "并肩走远",
                "shot_type": "远景",
                "action_zh": "两人并肩走过操场边的花树，花瓣飘落，镜头缓缓拉远",
                "dialogue": "明天……还在这里等你。",
                "camera_preset": "cinematic_pull_out",
                "intensity": "medium",
                "duration_s": 5.0,
            },
        ],
        "bgm_mood": {
            "id": "campus_light_piano",
            "name_zh": "清新校园 · 轻钢琴",
            "prompt_en": "light cheerful campus pop with soft piano, acoustic guitar plucks and gentle claps, sweet and nostalgic",
            "suggested_volume": 0.22,
        },
        "subtitle_style": {
            "id": "cute_round",
            "name_zh": "圆润可爱字幕",
            "description_zh": "圆体、白字粉色描边，底部居中，台词可配小表情符号",
            "font_hint": "圆体 / 幼圆",
        },
        "suggested_hashtags": ["#校园甜宠", "#青春日常", "#心动"],
    },
    {
        "id": "mystery_thriller",
        "name": "悬疑惊悚",
        "icon": "🌑",
        "tagline": "夜色伏笔 · 3–4 镜",
        "description": "雨夜走廊 → 门缝黑影 → 陌生短信 → 猛回头空无一人。适合悬疑伏笔、惊悚反转开场。",
        "aspect": "9:16",
        "shot_count": 4,
        "min_shots": 3,
        "max_shots": 4,
        "style_id": "cinematic",
        "default_character": "神情紧绷的年轻主角，深色外套，被雨打湿的头发",
        "style_lock_prefix": (
            "STYLE LOCK: dark suspense thriller, rainy night in an old apartment corridor, flickering "
            "fluorescent lights, cold cyan-green shadows with faint warm highlights, film grain, "
            "consistent lighting and location across every shot, vertical 9:16 composition"
        ),
        "character_lock_prefix": (
            "CHARACTER LOCK: keep the same protagonist's face, wet dark hair, dark jacket and age "
            "identical in every shot; do not change identity or costume"
        ),
        "beats": [
            {
                "shot": 1,
                "label": "雨夜走廊",
                "shot_type": "远景",
                "action_zh": "雨夜老楼走廊，声控灯忽明忽暗，主角背影停在紧闭的房门前，雨声敲窗",
                "dialogue": "",
                "camera_preset": "slow_dolly_in",
                "intensity": "subtle",
                "duration_s": 5.0,
            },
            {
                "shot": 2,
                "label": "门缝黑影",
                "shot_type": "中景",
                "action_zh": "主角缓缓回头，门缝后面一只眼睛与黑影一闪而过，走廊灯突然熄灭",
                "dialogue": "有人吗？",
                "camera_preset": "subtle_handheld_life",
                "intensity": "medium",
                "duration_s": 4.0,
            },
            {
                "shot": 3,
                "label": "陌生短信",
                "shot_type": "特写",
                "action_zh": "手机屏幕骤然亮起，陌生号码发来一条短信：「别回头」，主角瞳孔收缩",
                "dialogue": "别回头。",
                "camera_preset": "dolly_zoom_vertigo",
                "intensity": "strong",
                "duration_s": 4.0,
            },
            {
                "shot": 4,
                "label": "空无一人",
                "shot_type": "全景",
                "action_zh": "主角猛地回头，镜头急速拉远升起，走廊尽头空无一人，只有一扇门缓缓开了一条缝",
                "dialogue": "……是谁？",
                "camera_preset": "crane_rise_reveal",
                "intensity": "strong",
                "duration_s": 5.0,
            },
        ],
        "bgm_mood": {
            "id": "thriller_low_pulse",
            "name_zh": "悬疑低鸣 · 心跳脉冲",
            "prompt_en": "dark suspense underscore, low drone pulse, ticking clock, dissonant strings and sparse sudden hits",
            "suggested_volume": 0.25,
        },
        "subtitle_style": {
            "id": "cold_clean",
            "name_zh": "冷色极简字幕",
            "description_zh": "细体白字配深灰描边，底部居中，关键句可用冷青色或轻微抖动效果",
            "font_hint": "细黑体 / 等线 Light",
        },
        "suggested_hashtags": ["#悬疑惊悚", "#夜色伏笔", "#反转"],
    },
]

_COMIC_BY_ID = {p["id"]: p for p in COMIC_PRESETS}


def list_comic_presets() -> list[dict]:
    return copy.deepcopy(COMIC_PRESETS)


def get_comic_preset(preset_id: str) -> dict:
    pid = str(preset_id or "").strip()
    preset = _COMIC_BY_ID.get(pid)
    if not preset:
        raise OneClickError(f"没有这个漫剧模板：{pid or '（空）'}")
    return preset


def _select_beats(preset: dict, shot_count: int) -> list[dict]:
    beats = list(preset["beats"])
    n = max(int(preset.get("min_shots", 3)), min(int(preset.get("max_shots", len(beats))), int(shot_count)))
    if n >= len(beats):
        return beats[:n]
    # 少镜数时保留「开场 → 高潮/反转 → 收尾」的戏剧骨架
    if n == 3 and len(beats) >= 4:
        return [beats[0], beats[-2], beats[-1]]
    return beats[:n]


def expand_comic_preset(
    preset_id: str,
    *,
    premise: str = "",
    character: str = "",
    shot_count: int | None = None,
    title: str = "",
    base_seed: int = 100001,
    intensity: str | None = None,
) -> dict:
    """把「梗概 + 角色描述 + 漫剧模板」展开成可直接运行的 storyboard 工程（未保存）。

    - 9:16 竖屏；
    - 每镜都带角色 / 风格一致性锁前缀（同时写入工程 style_prompt / character 与每镜字段）；
    - 每镜按模板配对运镜（camera_preset 引用运镜模板 id），台词写入 subtitle 供字幕与声音提示；
    - 推荐 BGM 情绪与字幕样式保存在 project["comic"] 里。
    """
    preset = get_comic_preset(preset_id)
    premise = (premise or "").strip()
    character = (character or "").strip() or preset.get("default_character", "主角")
    n = shot_count if shot_count not in (None, "") else preset.get("shot_count", 4)
    try:
        n = int(n)
    except Exception as exc:
        raise OneClickError("镜头数必须是整数") from exc
    beats = _select_beats(preset, n)

    style_lock = preset["style_lock_prefix"]
    char_lock = preset["character_lock_prefix"]
    cam_ids = []
    scenes: list[dict] = []
    script_lines: list[str] = []
    for i, beat in enumerate(beats):
        cam = get_camera_preset(beat["camera_preset"])
        lvl = normalize_intensity(intensity if intensity not in (None, "") else beat.get("intensity"), default=cam["default_intensity"])
        action = str(beat.get("action_zh") or "").strip()
        scene_text = f"{premise}，{action}" if premise else action
        script_lines.append(scene_text)
        sc = storyboard.make_scene(scene_text, i, base_seed + i * 1000)
        sc["title"] = f"镜{i + 1}·{beat.get('label') or (action[:8] if action else '分镜')}"
        sc["prompt"] = scene_text
        sc["zh"] = scene_text
        sc["shot_type"] = str(beat.get("shot_type") or sc["shot_type"])
        sc["camera"] = cam["name"]
        sc["camera_preset"] = cam["id"]
        sc["camera_intensity"] = lvl
        sc["camera_motion_en"] = camera_motion_line(cam, lvl)
        sc["camera_motion_zh"] = camera_motion_line_zh(cam, lvl)
        sc["style_lock"] = style_lock
        sc["character_lock"] = char_lock
        sc["subtitle"] = str(beat.get("dialogue") or "").strip()
        sc["duration_s"] = float(beat.get("duration_s") or 4.0)
        sc["frames"] = frames_for_duration(sc["duration_s"])
        scenes.append(sc)
        cam_ids.append(cam["id"])

    script = "\n".join(script_lines)
    proj_title = (title or "").strip() or (f"{preset['name']}·{premise[:12]}" if premise else preset["name"])
    proj = storyboard.new_project(
        title=proj_title,
        script=script,
        style_id=preset.get("style_id", "cinematic"),
        aspect=preset.get("aspect", "9:16"),
        character={
            "name": "主角",
            "prompt_en": f"{char_lock} {character}".strip(),
            "appearance": character,
            "subject_definition": f"<Subject 1> is {character}. {char_lock}",
            "ref_image_path": "",
        },
        max_shots=len(beats),
        video={
            "model_type": FASTH3_OMNI_MODEL,
            "resolution": DEFAULT_RESOLUTION,
            "steps": DEFAULT_STEPS,
            "steps_locked": STEPS_LOCKED,
            "steps_note": STEPS_NOTE,
            "fps": DEFAULT_FPS,
            "low_vram": False,
            "profile": DEFAULT_PROFILE,
            "smart_inputs_chunker": "auto",
            "draft_preview": False,
        },
    )
    proj["style_prompt"] = style_lock
    proj["scenes"] = scenes
    proj["script"] = script
    proj["video"]["video_prompt_type"] = "I"
    proj["output"].update(
        {
            "transition": "fade",
            "transition_duration": 0.4,
            "burn_subtitles": True,
            "resolution": DEFAULT_RESOLUTION,
            "bgm_volume": float(preset["bgm_mood"].get("suggested_volume", 0.25)),
        }
    )
    proj["comic"] = {
        "schema": ONECLICK_SCHEMA,
        "preset_id": preset["id"],
        "preset_name": preset["name"],
        "tagline": preset["tagline"],
        "premise": premise,
        "character": character,
        "shot_count": len(beats),
        "camera_sequence": cam_ids,
        "dialogue_beats": [str(b.get("dialogue") or "") for b in beats],
        "bgm_mood": copy.deepcopy(preset["bgm_mood"]),
        "subtitle_style": copy.deepcopy(preset["subtitle_style"]),
        "suggested_hashtags": list(preset.get("suggested_hashtags") or []),
        "honest_note": COMIC_HONEST_NOTE,
        "unverified": True,
    }
    proj["oneclick"] = {"schema": ONECLICK_SCHEMA, "kind": "comic_storyboard", "preset_id": preset["id"]}
    return proj
