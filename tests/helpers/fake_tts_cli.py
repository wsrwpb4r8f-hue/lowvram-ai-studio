"""测试用假 TTS CLI：把文本写成一段正弦波 wav（时长 ≈ 0.09s × 字数）。

只用于「外部命令 TTS」与 API 端到端测试，证明工作台的命令组装、时长实测、字幕对齐、
ffmpeg 混音链路是真的跑通了——**不是**在假装有 TTS 模型。
"""
from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        print("用法：fake_tts_cli.py <text_file> <out.wav> [sr]", file=sys.stderr)
        return 2
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = Path(sys.argv[2])
    sr = int(sys.argv[3]) if len(sys.argv) > 3 else 16000
    n = max(1, len(text.strip()))
    dur = min(6.0, max(0.4, 0.09 * n))
    frames = int(sr * dur)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        buf = bytearray()
        for i in range(frames):
            v = int(12000 * math.sin(2 * math.pi * 220 * i / sr))
            buf += struct.pack("<h", v)
        w.writeframes(bytes(buf))
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
