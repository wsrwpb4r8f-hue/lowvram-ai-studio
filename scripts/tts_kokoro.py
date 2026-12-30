#!/usr/bin/env python
"""Kokoro-82M 中文配音助手（CPU，v3.0.0）。

由工作台以独立子进程调用，装在她自己的 Python 环境里（`pip install kokoro soundfile`，
中文还需要 `pip install "misaki[zh]"`；或 `pip install kokoro-onnx` 走 ONNX 版）。
**纯 CPU、不占显存**，是 8GB 卡上「一边跑 ComfyUI 一边配音」的安全选择。

用法：
    python tts_kokoro.py request.json

request.json：
    text     必填
    out      必填，输出 .wav
    voice    可选，默认 "zf_xiaoxiao"（中文女声）；常见：zf_xiaobei/zf_xiaoni/zf_xiaoyi/
             zm_yunjian/zm_yunxi/zm_yunxia/zm_yunyang
    speed    可选，默认 1.0（0.5–2.0）
    lang     可选，默认 "z"（中文）
    repo     可选，默认 "hexgrad/Kokoro-82M-v1.1-zh"
    engine   可选：auto（默认，先 kokoro 再 kokoro-onnx）/ kokoro / kokoro_onnx
    model    可选，kokoro-onnx 的 .onnx 路径
    voices   可选，kokoro-onnx 的 voices .bin 路径

输出：stdout 一行 JSON {"ok": true, "out": ..., "engine": ...}；失败 {"ok": false, "error": ...} 退出码 2。

许可：Kokoro 模型 Apache-2.0（含 v1.1-zh）；kokoro-onnx 代码 MIT。
⚠ 未验证，等本机实测：中文音色名与 misaki 中文包的组合按社区工程（Kokoro-82M-TTS）写法，
若版本不同会明确报错，不返回假音频。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def emit(obj: dict, code: int = 0) -> None:
    print(json.dumps(obj, ensure_ascii=False))
    sys.exit(code)


def synth_official(req: dict, out: str) -> None:
    import numpy as np  # noqa: F401
    import soundfile as sf
    from kokoro import KPipeline

    lang = req.get("lang") or "z"
    repo = req.get("repo") or "hexgrad/Kokoro-82M-v1.1-zh"
    pipeline = KPipeline(lang_code=lang, repo_id=repo)
    text = req["text"]
    voice = req.get("voice") or "zf_xiaoxiao"
    speed = float(req.get("speed") or 1.0)
    chunks = []
    sr = 24000
    for _, _, audio in pipeline(text, voice=voice, speed=speed):
        if audio is None:
            continue
        chunks.append(audio)
    if not chunks:
        raise RuntimeError("KPipeline 没有产出音频（检查 misaki[zh] 是否安装、音色名是否属于中文 v1.1-zh）")
    try:
        wav = np.concatenate(chunks)
    except Exception:
        wav = chunks[0]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, wav, sr)


def synth_onnx(req: dict, out: str) -> None:
    import soundfile as sf
    from kokoro_onnx import Kokoro

    model = (req.get("model") or "").strip()
    voices = (req.get("voices") or "").strip()
    if not model or not voices:
        raise RuntimeError("kokoro-onnx 需要 model（.onnx）与 voices（.bin）路径")
    kokoro = Kokoro(model, voices)
    lang = req.get("lang") or "cmn"
    samples, sr = kokoro.create(
        req["text"],
        voice=req.get("voice") or "zf_xiaoxiao",
        speed=float(req.get("speed") or 1.0),
        lang=lang,
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, samples, sr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    args = ap.parse_args()
    try:
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    except Exception as exc:
        emit({"ok": False, "error": f"读不到请求 JSON：{exc}"}, 2)
    text = (req.get("text") or "").strip()
    out = (req.get("out") or "").strip()
    if not text or not out:
        emit({"ok": False, "error": "text / out 不能为空"}, 2)
    engine = (req.get("engine") or "auto").strip()
    errors = []
    order = ["kokoro", "kokoro_onnx"] if engine == "auto" else [engine]
    for name in order:
        try:
            if name == "kokoro":
                synth_official(req, out)
            elif name == "kokoro_onnx":
                synth_onnx(req, out)
            else:
                emit({"ok": False, "error": f"未知 engine：{name}"}, 2)
            if Path(out).exists() and Path(out).stat().st_size > 1024:
                emit({"ok": True, "out": out, "engine": name})
            errors.append(f"{name}：产出为空")
        except Exception as exc:
            errors.append(f"{name}：{type(exc).__name__}: {exc}")
            print(f"[warn] {name} 失败：{exc}\n{traceback.format_exc()[-800:]}", file=sys.stderr)
    emit({"ok": False, "error": "；".join(errors) or "没有可用引擎（pip install kokoro soundfile 或 kokoro-onnx）"}, 2)


if __name__ == "__main__":
    main()
