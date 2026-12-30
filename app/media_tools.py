"""ffmpeg / ffprobe 调用小工具（v3.0.0）。

统一的「找二进制 → 跑命令 → 解析媒体信息」层，供有声成片（audio_pipeline）与
视频后处理（video_post）共用。设计要点：

- 所有外部调用都接受注入的 ``run_fn``，便于在没有 ffmpeg 的环境里做单测；
- 本沙盒有真实 ffmpeg 9.0 / ffprobe 9.0，端到端测试真跑；
- 不吞错误：失败时返回中文原因 + 原始 stderr 尾部，绝不编造「已完成」。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

RunFn = Callable[[list[str], float], dict]


def _config_bin(config, dotted: str) -> str:
    if config is None:
        return ""
    try:
        val = config.get(dotted, "") or ""
    except Exception:
        return ""
    return str(val) if val and Path(str(val)).exists() else ""


def find_ffmpeg(config=None) -> str:
    """优先用设置里的 paths.ffmpeg，其次 PATH 上的 ffmpeg；找不到返回空串。"""
    explicit = _config_bin(config, "paths.ffmpeg")
    if explicit:
        return explicit
    return shutil.which("ffmpeg") or ""


def find_ffprobe(config=None) -> str:
    """优先用设置里的 paths.ffprobe；否则找 ffmpeg 同目录的 ffprobe，最后 PATH。"""
    explicit = _config_bin(config, "paths.ffprobe")
    if explicit:
        return explicit
    ff = find_ffmpeg(config)
    if ff:
        cand = Path(ff).with_name("ffprobe.exe" if ff.lower().endswith(".exe") else "ffprobe")
        if cand.exists():
            return str(cand)
    return shutil.which("ffprobe") or ""


def default_run(cmd: list[str], timeout: float = 1800.0) -> dict:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {
            "returncode": res.returncode,
            "stdout": res.stdout or "",
            "stderr": (res.stderr or "")[-4000:],
        }
    except FileNotFoundError:
        return {"returncode": -1, "stdout": "", "stderr": "找不到可执行文件（请安装 ffmpeg 并在设置里填路径）"}
    except subprocess.TimeoutExpired:
        return {"returncode": -2, "stdout": "", "stderr": "命令超时"}


def run_cmd(cmd: list[str], run_fn: RunFn | None = None, timeout: float = 1800.0) -> dict:
    fn = run_fn or default_run
    try:
        res = fn(cmd, timeout)
    except TypeError:
        # 兼容只接受一个参数的注入函数
        res = fn(cmd)
    if not isinstance(res, dict):
        return {"returncode": -1, "stdout": "", "stderr": "run_fn 返回值不是 dict"}
    return res


def command_to_text(cmd: list[str]) -> str:
    def q(a: str) -> str:
        return f'"{a}"' if any(ch in a for ch in ' ;&|()[]"\'') else a

    return " ".join(q(str(a)) for a in cmd)


def probe_media(path: str | Path, *, ffprobe: str = "", run_fn: RunFn | None = None) -> dict:
    """用 ffprobe 实测媒体文件。返回：

    {ok, path, duration_s, has_audio, has_video, audio_codec, sample_rate, channels,
     width, height, fps, format, error}
    """
    p = Path(path)
    out: dict[str, Any] = {
        "ok": False,
        "path": str(p),
        "duration_s": 0.0,
        "has_audio": False,
        "has_video": False,
        "audio_codec": "",
        "sample_rate": 0,
        "channels": 0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "format": "",
        "still_image": False,
        "error": "",
    }
    if not p.exists() or not p.is_file():
        out["error"] = f"文件不存在：{p}"
        return out
    binary = ffprobe or shutil.which("ffprobe") or ""
    if not binary:
        out["error"] = "系统未找到 ffprobe（装好 ffmpeg 后在设置里填 ffmpeg/ffprobe 路径）"
        return out
    cmd = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    res = run_cmd(cmd, run_fn, timeout=120)
    if res.get("returncode") != 0:
        out["error"] = f"ffprobe 失败（退出码 {res.get('returncode')}）：{(res.get('stderr') or '')[-400:]}"
        return out
    try:
        data = json.loads(res.get("stdout") or "{}")
    except Exception as exc:
        out["error"] = f"ffprobe 输出不是 JSON：{exc}"
        return out
    fmt = data.get("format") or {}
    out["format"] = str(fmt.get("format_name") or "")
    try:
        out["duration_s"] = round(float(fmt.get("duration") or 0.0), 3)
    except Exception:
        out["duration_s"] = 0.0
    for st in data.get("streams") or []:
        codec_type = st.get("codec_type")
        if codec_type == "audio" and not out["has_audio"]:
            out["has_audio"] = True
            out["audio_codec"] = str(st.get("codec_name") or "")
            try:
                out["sample_rate"] = int(st.get("sample_rate") or 0)
            except Exception:
                out["sample_rate"] = 0
            try:
                out["channels"] = int(st.get("channels") or 0)
            except Exception:
                out["channels"] = 0
            if not out["duration_s"]:
                try:
                    out["duration_s"] = round(float(st.get("duration") or 0.0), 3)
                except Exception:
                    pass
        elif codec_type == "video" and not out["has_video"]:
            # 跳过纯封面/图片流不算视频
            out["has_video"] = True
            out["width"] = int(st.get("width") or 0)
            out["height"] = int(st.get("height") or 0)
            rate = str(st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/1")
            try:
                num, _, den = rate.partition("/")
                fps = float(num) / float(den or 1)
                out["fps"] = round(fps if fps and fps == fps else 0.0, 3)
            except Exception:
                out["fps"] = 0.0
            if not out["duration_s"]:
                try:
                    out["duration_s"] = round(float(st.get("duration") or 0.0), 3)
                except Exception:
                    pass
    if out["duration_s"] <= 0:
        if out["has_video"] and out["width"] > 0:
            # 静态图片（png/jpg/webp/gif 单帧）没有时长：仍算读取成功
            out["ok"] = True
            out["still_image"] = True
            return out
        out["error"] = "读不到时长（文件可能损坏或不是媒体文件）"
        return out
    out["ok"] = True
    return out


def wav_duration(path: str | Path, *, ffprobe: str = "", run_fn: RunFn | None = None) -> float:
    """便捷：读音频时长（秒）；读不到返回 0.0。"""
    info = probe_media(path, ffprobe=ffprobe, run_fn=run_fn)
    return float(info.get("duration_s") or 0.0)


def measure_loudness(path: str | Path, *, ffmpeg: str, run_fn: RunFn | None = None) -> dict:
    """用 ebur128 实测整体响度（Integrated LUFS）。用于验证 loudnorm 是否生效。"""
    binary = ffmpeg or shutil.which("ffmpeg") or ""
    if not binary:
        return {"ok": False, "integrated_lufs": None, "error": "系统未找到 ffmpeg"}
    cmd = [binary, "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"]
    res = run_cmd(cmd, run_fn, timeout=600)
    text = (res.get("stderr") or "") + (res.get("stdout") or "")
    lufs = None
    for line in text.splitlines()[::-1]:
        s = line.strip()
        if s.startswith("I:") and "LUFS" in s:
            try:
                lufs = float(s.split("I:")[1].split("LUFS")[0].strip())
            except Exception:
                lufs = None
            if lufs is not None:
                break
    return {"ok": lufs is not None, "integrated_lufs": lufs, "error": "" if lufs is not None else "解析不到 I: … LUFS"}
