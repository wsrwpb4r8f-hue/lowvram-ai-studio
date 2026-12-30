#!/usr/bin/env python
"""ACE-Step 1.5 本地配乐/音效生成助手（v3.0.0）。

由工作台以独立子进程调用，必须在 **ACE-Step 1.5 自己的环境**里运行
（`git clone https://github.com/ACE-Music/ACE-Step-1.5 && uv sync`，见 RESEARCH_V3.md §1.3）。
生成期间会占 GPU，所以工作台调用前会走 `gpu_mutex.acquire("audio")`：
先把 ComfyUI `/free`、停掉 WanGP 子进程，看到空闲显存够了才启动；跑完立刻释放。

用法：
    python music_acestep.py request.json

request.json：
    out           必填，输出音频路径（.wav/.flac/.mp3，按扩展名保存）
    caption       必填，音乐描述，例如 "calm guzheng and strings, cinematic, 70 bpm"
    lyrics        可选，歌词（支持中文），留空则纯器乐
    duration      可选，秒数，默认 30（8GB 档建议 ≤120；≤4GB 档 ≤240）
    bpm           可选，默认 0（自动）
    seed          可选
    config_path   可选，DiT 配置，默认 "acestep-v15-turbo"
    lm_model_path 可选，默认 "acestep-5Hz-lm-0.6B"（6–12GB 档推荐；≤6GB 可传空串关掉 LM）
    backend       可选，vllm / pt / auto，默认 auto（<8GB 官方限制只能 pt）
    device        可选，默认 "cuda"
    project_root  可选，ACE-Step 仓库根目录（默认取当前工作目录）
    offload       可选，auto / cpu / none

输出：stdout 一行 JSON {"ok": true, "out": ..., "seed": ...}；失败 {"ok": false, "error": ...} 退出码 2。

许可：ACE-Step 1.5 为 MIT；模型权重同样 MIT（HuggingFace `ACE-Music/Ace-Step1.5`）。
⚠ 未验证，等本机实测：本脚本按官方 `docs/en/INFERENCE.md` 的 `generate_music(...)` 写法编写，
字段名或返回结构变化时会明确报错，不返回假音频。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path


def emit(obj: dict, code: int = 0) -> None:
    print(json.dumps(obj, ensure_ascii=False))
    sys.exit(code)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("request")
    args = ap.parse_args()
    try:
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    except Exception as exc:
        emit({"ok": False, "error": f"读不到请求 JSON：{exc}"}, 2)

    out = (req.get("out") or "").strip()
    caption = (req.get("caption") or "").strip()
    if not out or not caption:
        emit({"ok": False, "error": "out / caption 不能为空"}, 2)

    try:
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler
    except Exception as exc:
        emit({"ok": False, "error": f"导入 acestep 失败：{exc}（先按 docs/en/INSTALL.md 用 uv sync 装好 ACE-Step 1.5）"}, 2)

    project_root = (req.get("project_root") or ".").strip()
    device = (req.get("device") or "cuda").strip()
    config_path = (req.get("config_path") or "acestep-v15-turbo").strip()
    lm_model = (req.get("lm_model_path") if req.get("lm_model_path") is not None else "acestep-5Hz-lm-0.6B").strip()
    backend = (req.get("backend") or "auto").strip()
    offload = (req.get("offload") or "auto").strip()

    out_path = Path(out)
    save_dir = out_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        dit = AceStepHandler()
        kwargs = {"project_root": project_root, "config_path": config_path, "device": device}
        if offload in ("cpu", "auto", "none"):
            kwargs["offload_to_cpu"] = offload if offload != "none" else False
        try:
            dit.initialize_service(**kwargs)
        except TypeError:
            # 老版本签名不接受 offload_to_cpu：退回最小参数
            dit.initialize_service(project_root=project_root, config_path=config_path, device=device)

        llm = None
        if lm_model:
            llm = LLMHandler()
            try:
                llm.initialize(
                    checkpoint_dir=str(Path(project_root) / "checkpoints"),
                    lm_model_path=lm_model,
                    backend=backend if backend != "auto" else "pt",
                    device=device,
                )
            except Exception as exc:
                print(f"[warn] LLM 初始化失败（将只用 DiT 生成）：{exc}", file=sys.stderr)
                llm = None

        params = GenerationParams(
            caption=caption,
            lyrics=(req.get("lyrics") or ""),
            bpm=int(req.get("bpm") or 0),
            duration=float(req.get("duration") or 30),
        )
        if req.get("seed") not in (None, ""):
            try:
                params.seed = int(req["seed"])
            except Exception:
                pass
        config = GenerationConfig(batch_size=1, audio_format=out_path.suffix.lstrip(".") or "wav")
        result = generate_music(dit, llm, params, config, save_dir=str(save_dir))
        audios = getattr(result, "audios", None) or (result.get("audios") if isinstance(result, dict) else None) or []
        ok = bool(getattr(result, "success", True)) if not isinstance(result, dict) else bool(result.get("success"))
        if not ok or not audios:
            err = getattr(result, "error", "") if not isinstance(result, dict) else result.get("error", "")
            emit({"ok": False, "error": f"ACE-Step 生成失败：{err or '没有返回音频'}"}, 2)
        src = audios[0].get("path") if isinstance(audios[0], dict) else getattr(audios[0], "path", "")
        if not src or not Path(src).exists():
            emit({"ok": False, "error": f"ACE-Step 报告成功但找不到音频文件：{src}"}, 2)
        if Path(src).resolve() != out_path.resolve():
            shutil.copy2(src, out_path)
        seed = None
        try:
            seed = (audios[0].get("params") or {}).get("seed") if isinstance(audios[0], dict) else None
        except Exception:
            seed = None
        emit({"ok": True, "out": str(out_path), "seed": seed, "source": str(src)})
    except SystemExit:
        raise
    except Exception as exc:
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}, 2)


if __name__ == "__main__":
    main()
