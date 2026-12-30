#!/usr/bin/env python
"""Qwen3-TTS 本地合成助手（v3.0.0）。

由「低显存 AI 工作台」以独立子进程调用，**必须**在她自己的 Python 环境里运行
（该环境装了 `qwen-tts`，见 RESEARCH_V3.md §1.1）。工作台本身不 import torch，
也不与 ComfyUI / WanGP 共用环境。

用法：
    python tts_qwen3.py request.json

request.json 字段（全部 UTF-8）：
    model        必填，HF 模型 id 或本地目录，例如
                 "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    mode         可选，custom / design / clone；缺省按模型名判断
    text         必填，要合成的文本
    language     可选，默认 "Chinese"（也支持 "Auto"）
    speaker      custom 模式必填，例如 "Vivian"/"Serena"/"Uncle_Fu"/"Dylan"/"Eric"
    instruct     可选，指令（语气/情绪），1.7B 的 CustomVoice/VoiceDesign 支持
    ref_audio    clone 模式必填，参考音频路径（3 秒以上）
    ref_text     clone 模式建议填（参考音频对应的文字）；不填则只用音色向量
    x_vector_only 可选，true 时不需要 ref_text（音色相似度会略降）
    device       可选，默认 "cuda:0"
    dtype        可选，默认 "bfloat16"
    attn         可选，默认 "sdpa"（v4.3.0：Windows 8GB 固定 bfloat16 + sdpa，免编译 flash-attn）
    out          必填，输出 .wav 路径

输出：stdout 打印一行 JSON {"ok": true, "out": ..., "sample_rate": ...}；
失败时 {"ok": false, "error": "..."}，退出码 2。绝不伪造成功。

⚠ 未验证，等本机实测：本脚本按官方 README 的 API 名称编写
（`generate_custom_voice` / `generate_voice_design` / `generate_voice_clone`），
但本机 qwen-tts 版本若改了签名，会在这里明确报错而不是返回假音频。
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


def detect_mode(model: str) -> str:
    low = (model or "").lower()
    if "voicedesign" in low or "voice-design" in low:
        return "design"
    if "-base" in low or "base" == low.rsplit("/", 1)[-1]:
        return "clone"
    return "custom"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request", help="请求 JSON 文件路径")
    args = ap.parse_args()
    try:
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    except Exception as exc:
        emit({"ok": False, "error": f"读不到请求 JSON：{exc}"}, 2)

    text = (req.get("text") or "").strip()
    out = (req.get("out") or "").strip()
    model = (req.get("model") or "").strip()
    if not text:
        emit({"ok": False, "error": "text 为空"}, 2)
    if not out:
        emit({"ok": False, "error": "out 为空"}, 2)
    if not model:
        emit({"ok": False, "error": "model 为空（填 HF id 或本地模型目录）"}, 2)

    mode = (req.get("mode") or detect_mode(model)).strip()
    language = req.get("language") or "Chinese"
    device = req.get("device") or "cuda:0"
    dtype_name = req.get("dtype") or "bfloat16"
    attn = req.get("attn") or "sdpa"

    try:
        import torch
        import soundfile as sf
        from qwen_tts import Qwen3TTSModel
    except Exception as exc:
        emit({"ok": False, "error": f"导入 qwen-tts / torch / soundfile 失败：{exc}（先 pip install -U qwen-tts soundfile）"}, 2)

    dtype = getattr(torch, dtype_name, None) or torch.bfloat16

    def load(attn_impl: str):
        return Qwen3TTSModel.from_pretrained(
            model,
            device_map=device,
            dtype=dtype,
            attn_implementation=attn_impl,
        )

    try:
        try:
            tts = load(attn)
        except Exception as exc:
            if attn != "sdpa":
                print(f"[warn] 用 {attn} 加载失败（{exc}），回退 sdpa", file=sys.stderr)
                tts = load("sdpa")
            else:
                raise

        if mode == "clone":
            ref_audio = (req.get("ref_audio") or "").strip()
            if not ref_audio:
                emit({"ok": False, "error": "clone 模式需要 ref_audio（3 秒以上的参考音频）"}, 2)
            kwargs = {
                "text": text,
                "language": language,
                "ref_audio": ref_audio,
            }
            ref_text = (req.get("ref_text") or "").strip()
            if ref_text:
                kwargs["ref_text"] = ref_text
            if req.get("x_vector_only"):
                kwargs["x_vector_only_mode"] = True
            wavs, sr = tts.generate_voice_clone(**kwargs)
        elif mode == "design":
            instruct = (req.get("instruct") or "").strip()
            if not instruct:
                emit({"ok": False, "error": "design 模式需要 instruct（例如「低沉温和的男声，语速偏慢」）"}, 2)
            wavs, sr = tts.generate_voice_design(text=text, language=language, instruct=instruct)
        else:
            speaker = (req.get("speaker") or "Vivian").strip()
            kwargs = {"text": text, "language": language, "speaker": speaker}
            instruct = (req.get("instruct") or "").strip()
            if instruct:
                if "1.7b" not in model.lower():
                    print("[warn] 只有 1.7B 支持 instruct 情绪指令；0.6B 会忽略 instruct", file=sys.stderr)
                kwargs["instruct"] = instruct
            wavs, sr = tts.generate_custom_voice(**kwargs)

        if not wavs:
            emit({"ok": False, "error": "模型返回空音频"}, 2)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, wavs[0], sr)
        emit({"ok": True, "out": out, "sample_rate": int(sr), "mode": mode, "model": model})
    except SystemExit:
        raise
    except Exception as exc:
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}, 2)


if __name__ == "__main__":
    main()
