"""真·离线反推提示词与提示词润色（v2.0.0）。

可插拔反推器注册表：
- `wd14_vit_v3`：WD14 Tagger v3 ONNX（SmilingWolf/wd-vit-tagger-v3，Apache-2.0，model.onnx 379MB + selected_tags.csv）
  强制 `CPUExecutionProvider`（不抢 8GB 显存），标签模式。
- `florence2`：Florence-2-base-ft ONNX（onnx-community/Florence-2-base-ft，MIT，INT8 四图约 270MB）自然语言模式；
  需要 onnxruntime + transformers + optimum，**未在沙盒跑真实权重（未验证，等本机实测）**。
- `external`：兼容 v0.1 的 `generation.reverse_prompt_cmd` 外部命令。

铁律：不预下载任何权重；未装权重/依赖时明确返回「未安装本地反推模型，已降级到图片元数据读取 / 近似反推」，
并附上真实的 PNG 元数据解析结果，绝不伪造标签或描述。
"""
from __future__ import annotations

import csv
import io
import math
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .metadata import backfill_from_metadata

NOTE = "近似反推，非原始提示词"
DEGRADED_MESSAGE = "未安装本地反推模型，已降级到图片元数据读取 / 近似反推"

# ---------------- 模型下载清单（不预下载） ----------------
WD14_REPO = "SmilingWolf/wd-vit-tagger-v3"
WD14_FILES = [
    {
        "name": "model.onnx",
        "size_mb": 379,
        "sha256": "35f23693620b668f4d53fd3c62bf65e40af739bc52c7eb0fbc49258b58d065b6",
        "note": "WD14 v3 ViT（Danbooru 至 2024-02，10,861 词），ONNX 权重",
    },
    {"name": "selected_tags.csv", "size_mb": 1, "sha256": "", "note": "标签表（tag_id,name,category,count）"},
]

FLORENCE_REPO = "onnx-community/Florence-2-base-ft"
FLORENCE_FILES = [
    {"name": "onnx/vision_encoder_quantized.onnx", "size_mb": 93.7, "sha256": "", "note": "视觉编码器（INT8）"},
    {"name": "onnx/encoder_model_quantized.onnx", "size_mb": 43.7, "sha256": "", "note": "文本编码器（INT8）"},
    {"name": "onnx/decoder_model_merged_quantized.onnx", "size_mb": 98.2, "sha256": "", "note": "解码器（INT8，含 past）"},
    {"name": "onnx/embed_tokens_quantized.onnx", "size_mb": 30.0, "sha256": "", "note": "词嵌入（INT8）"},
    {"name": "tokenizer.json", "size_mb": 1, "sha256": "", "note": "分词器"},
    {"name": "preprocessor_config.json", "size_mb": 0.01, "sha256": "", "note": "图像预处理配置"},
]

BACKEND_META: dict[str, dict[str, Any]] = {
    "wd14_vit_v3": {
        "id": "wd14_vit_v3",
        "name": "WD14 Tagger v3（ViT ONNX，标签模式）",
        "mode": "tags",
        "license": "Apache-2.0",
        "repo": WD14_REPO,
        "source": f"https://huggingface.co/{WD14_REPO}",
        "files": WD14_FILES,
        "total_size_mb": 380,
        "cpu_only": True,
        "unverified": True,
        "note": "推荐默认：CPU 推理 0 显存；输出 Danbooru 标签（逗号分隔），二次元/插画最准，写实图也能用。",
    },
    "florence2": {
        "id": "florence2",
        "name": "Florence-2-base-ft（ONNX INT8，自然语言模式）",
        "mode": "nl",
        "license": "MIT",
        "repo": FLORENCE_REPO,
        "source": f"https://huggingface.co/{FLORENCE_REPO}",
        "files": FLORENCE_FILES,
        "total_size_mb": 270,
        "cpu_only": True,
        "unverified": True,
        "note": "自然语言一句描述（<MORE_DETAILED_CAPTION>）；需要 onnxruntime + transformers + optimum，未在本机验证，等本机实测。",
        "requires": ["onnxruntime", "transformers", "optimum"],
    },
    "external": {
        "id": "external",
        "name": "外部自定义命令（v0.1 兼容）",
        "mode": "custom",
        "license": "取决于你配置的程序",
        "repo": "",
        "source": "",
        "files": [],
        "total_size_mb": 0,
        "cpu_only": False,
        "unverified": True,
        "note": "设置里 generation.reverse_prompt_cmd；调用时把图片路径作为最后一个参数，标准输出即提示词。",
    },
}

BACKEND_PRIORITY = ("wd14_vit_v3", "florence2", "external")


# ---------------- 纯函数：预处理/筛选 ----------------
def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def preprocess_wd14(image_bytes: bytes, size: int = 448) -> Any:
    """WD14 v3 预处理：白底补方 → 缩放到 448 → float32 NHWC BGR（0..255）。返回 numpy 数组。"""
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img).convert("RGB")
    else:
        img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    canvas = canvas.resize((size, size), Image.BICUBIC)
    arr = np.asarray(canvas, dtype=np.float32)
    arr = arr[:, :, ::-1]  # RGB → BGR
    return np.expand_dims(arr, 0)


def parse_selected_tags_csv(text: str) -> list[dict]:
    """解析 selected_tags.csv → [{tag_id, name, category, count}]。"""
    rows: list[dict] = []
    reader = csv.DictReader(io.StringIO(text or ""))
    for r in reader:
        try:
            rows.append(
                {
                    "tag_id": int(r.get("tag_id") or len(rows)),
                    "name": (r.get("name") or "").strip(),
                    "category": int(r.get("category") or 0),
                    "count": int(r.get("count") or 0),
                }
            )
        except Exception:
            continue
    return rows


def select_tags(
    probs: list[float],
    tag_rows: list[dict],
    *,
    threshold: float = 0.35,
    general_only: bool = True,
    include_character: bool = False,
    max_tags: int = 30,
) -> list[dict]:
    """按 sigmoid 概率筛选标签：category 0=通用、4=角色、9=评级（评级默认丢弃）。"""
    out: list[dict] = []
    for i, p in enumerate(probs):
        if i >= len(tag_rows):
            break
        row = tag_rows[i]
        cat = row.get("category", 0)
        if cat == 9:
            continue
        if cat == 4 and not include_character:
            continue
        if general_only and cat not in (0, 4):
            continue
        if p < threshold:
            continue
        out.append({"tag": row["name"].replace("_", " "), "raw": row["name"], "prob": round(float(p), 3), "category": cat})
    out.sort(key=lambda x: -x["prob"])
    return out[:max_tags]


def format_tags(tags: list[dict], *, escape: bool = True) -> str:
    parts = []
    for t in tags:
        name = t["tag"]
        if escape and ("(" in name or "[" in name):
            name = name.replace("(", "\\(").replace(")", "\\)").replace("[", "\\[").replace("]", "\\]")
        parts.append(name)
    return ", ".join(parts)


# ---------------- 反推器 ----------------
class BasePrompter:
    id = "base"

    def __init__(self, config):
        self.config = config

    def model_dir(self) -> Path:
        return Path(self.config.data_dir) / "models" / self.id

    def required_files(self) -> list[str]:
        return []

    def missing_files(self) -> list[str]:
        d = self.model_dir()
        return [f for f in self.required_files() if not (d / f).exists()]

    def dependency_status(self) -> list[str]:
        missing: list[str] = []
        for mod in BACKEND_META.get(self.id, {}).get("requires", []):
            try:
                __import__(mod)
            except Exception:
                missing.append(mod)
        return missing

    def describe(self) -> dict:
        meta = dict(BACKEND_META[self.id])
        miss = self.missing_files()
        dep = self.dependency_status()
        installed = not miss and not dep
        meta.update(
            {
                "model_dir": str(self.model_dir()),
                "missing_files": miss,
                "missing_dependencies": dep,
                "installed": installed,
                "status": "installed" if installed else ("needs_dependencies" if not miss else "not_installed"),
                "status_label": "已安装" if installed else ("缺依赖：" + "、".join(dep) if not miss else "未安装权重（不会自动下载）"),
                "download_manifest": [
                    {
                        "name": f["name"],
                        "size_mb": f["size_mb"],
                        "sha256": f.get("sha256", ""),
                        "url": f"{self.config.hf_endpoint}/{meta['repo']}/resolve/main/{f['name']}" if meta.get("repo") else "",
                        "target": str(self.model_dir() / f["name"]),
                    }
                    for f in meta.get("files", [])
                ],
                "download_note": "只列清单，不预下载；需要时手动点「模型中心 → 粘贴链接下载」（镜像域名不会发送 HF Token）或自行放置到 model_dir。",
                "note_text": meta.get("note", ""),
            }
        )
        return meta

    def run(self, image_bytes: bytes, options: dict | None = None) -> dict:
        raise NotImplementedError


class WD14OnnxPrompter(BasePrompter):
    id = "wd14_vit_v3"

    def required_files(self) -> list[str]:
        return ["model.onnx", "selected_tags.csv"]

    def run(self, image_bytes: bytes, options: dict | None = None) -> dict:
        opts = options or {}
        t0 = time.time()
        miss = self.missing_files()
        if miss:
            return {"ok": False, "installed": False, "backend": self.id, "reason": f"未安装 WD14 权重（缺 {', '.join(miss)}）", "prompt": "", "tags": []}
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as exc:
            return {"ok": False, "installed": False, "backend": self.id, "reason": f"缺少 onnxruntime：{exc}（pip install onnxruntime）", "prompt": "", "tags": []}
        try:
            d = self.model_dir()
            # 强制 CPU：绝不与 ComfyUI / WanGP 抢 8GB 显存
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(opts.get("threads", 4)))
            sess = ort.InferenceSession(str(d / "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
            used_providers = sess.get_providers()
            inp = sess.get_inputs()[0]
            tag_rows = parse_selected_tags_csv((d / "selected_tags.csv").read_text(encoding="utf-8", errors="ignore"))
            arr = preprocess_wd14(image_bytes, size=int(getattr(inp, "shape", [None, 448, 448, 3])[1] or 448)) if hasattr(inp, "shape") else preprocess_wd14(image_bytes)
            feed = {inp.name: arr}
            # v3 的 ViT 模型可能有第二个 embedding 输出；只取第一个（标签概率）
            outputs = sess.run([sess.get_outputs()[0].name], feed)
            raw = outputs[0][0]
            probs = [sigmoid(float(v)) for v in raw]
            if len(tag_rows) and len(raw) != len(tag_rows):
                return {"ok": False, "installed": True, "backend": self.id, "reason": f"输出维度 {len(raw)} 与标签表 {len(tag_rows)} 不一致（model.onnx 与 selected_tags.csv 版本不配套）", "prompt": "", "tags": []}
            tags = select_tags(
                probs,
                tag_rows,
                threshold=float(opts.get("threshold", 0.35)),
                general_only=bool(opts.get("general_only", True)),
                include_character=bool(opts.get("include_character", False)),
                max_tags=int(opts.get("max_tags", 30)),
            )
            return {
                "ok": True,
                "installed": True,
                "backend": self.id,
                "mode": "tags",
                "provider": used_providers[0] if used_providers else "CPUExecutionProvider",
                "tags": tags,
                "prompt": format_tags(tags),
                "elapsed_ms": round((time.time() - t0) * 1000, 1),
                "note": NOTE,
                "unverified": True,
            }
        except Exception as exc:
            return {"ok": False, "installed": True, "backend": self.id, "reason": f"WD14 推理失败：{exc}", "prompt": "", "tags": []}


class Florence2OnnxPrompter(BasePrompter):
    id = "florence2"

    def required_files(self) -> list[str]:
        return [f["name"] for f in FLORENCE_FILES if f["name"].endswith(".onnx")]

    def run(self, image_bytes: bytes, options: dict | None = None) -> dict:
        opts = options or {}
        t0 = time.time()
        miss = self.missing_files()
        if miss:
            return {"ok": False, "installed": False, "backend": self.id, "reason": f"未安装 Florence-2 ONNX 权重（缺 {len(miss)} 个文件）", "prompt": "", "tags": []}
        dep = self.dependency_status()
        if dep:
            return {"ok": False, "installed": False, "backend": self.id, "reason": f"缺少依赖：{'、'.join(dep)}（pip install onnxruntime transformers optimum[onnxruntime]）", "prompt": "", "tags": []}
        try:
            import numpy as np  # type: ignore
            import onnxruntime as ort  # type: ignore
            from PIL import Image  # type: ignore
            from transformers import AutoProcessor  # type: ignore

            d = self.model_dir()
            task = opts.get("task") or "<MORE_DETAILED_CAPTION>"
            processor = AutoProcessor.from_pretrained(str(d), trust_remote_code=False)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            inputs = processor(text=task, images=image, return_tensors="np")
            # 说明：完整 Florence-2 ONNX 图（vision_encoder + encoder_model + decoder_model_merged）手动逐步喂入
            # 需要与导出图完全对齐的输入名；此处按 onnx-community 导出约定实现，**未验证，等本机实测**，
            # 任何形状/输入名不一致都会返回明确错误，绝不返回假结果。
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, int(opts.get("threads", 4)))
            prov = ["CPUExecutionProvider"]
            vision = ort.InferenceSession(str(d / "onnx" / "vision_encoder_quantized.onnx"), so, providers=prov)
            encoder = ort.InferenceSession(str(d / "onnx" / "encoder_model_quantized.onnx"), so, providers=prov)
            decoder = ort.InferenceSession(str(d / "onnx" / "decoder_model_merged_quantized.onnx"), so, providers=prov)
            pixel_values = inputs["pixel_values"].astype(np.float32)
            img_feats = vision.run(None, {vision.get_inputs()[0].name: pixel_values})[0]
            input_ids = inputs["input_ids"].astype(np.int64)
            enc_out = encoder.run(None, {encoder.get_inputs()[0].name: input_ids, encoder.get_inputs()[1].name: img_feats})
            last_hidden = enc_out[0]
            past = {}
            for i, init in enumerate(decoder.get_inputs()):
                if init.name.startswith("past_key_values"):
                    # 取 encoder 输出里对应的 k/v（按导出顺序：key 在前 value 在后）
                    src_idx = (i - 2) % max(1, len(enc_out) - 1) + 1 if len(enc_out) > 1 else 0
                    past[init.name] = enc_out[min(src_idx, len(enc_out) - 1)]
            gen_ids = [int(input_ids[0, -1])]
            decoder_input_names = [i.name for i in decoder.get_inputs()]
            max_new = int(opts.get("max_new_tokens", 48))
            for _ in range(max_new):
                feeds = {decoder_input_names[0]: last_hidden, decoder_input_names[1]: np.array([[gen_ids[-1]]], dtype=np.int64)}
                feeds.update(past)
                outs = decoder.run(None, feeds)
                logits = outs[0]
                next_id = int(np.argmax(logits[0, -1, :]))
                gen_ids.append(next_id)
                if next_id == getattr(processor.tokenizer, "eos_token_id", 2):
                    break
                if len(outs) > 1 and len(outs) - 1 == len(past):
                    for j, (k, _v) in enumerate(past.items()):
                        past[k] = outs[1 + j]
            text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            return {"ok": bool(text), "installed": True, "backend": self.id, "mode": "nl", "provider": "CPUExecutionProvider", "prompt": text, "tags": [], "elapsed_ms": round((time.time() - t0) * 1000, 1), "note": NOTE, "unverified": True}
        except Exception as exc:
            return {"ok": False, "installed": True, "backend": self.id, "reason": f"Florence-2 ONNX 推理失败（未验证路径，等本机实测）：{exc}", "prompt": "", "tags": []}


class ExternalCommandPrompter(BasePrompter):
    id = "external"

    def __init__(self, config, command: str = ""):
        super().__init__(config)
        self.command = (command or "").strip()

    def describe(self) -> dict:
        meta = super().describe()
        meta.update({"installed": bool(self.command), "status": "installed" if self.command else "not_installed", "status_label": "已配置外部命令" if self.command else "未配置（设置 → generation.reverse_prompt_cmd）"})
        return meta

    def run(self, image_bytes: bytes, options: dict | None = None) -> dict:
        if not self.command:
            return {"ok": False, "installed": False, "backend": self.id, "reason": "未配置外部反推命令", "prompt": "", "tags": []}
        tmp_dir = self.config.temp_dir
        with tempfile.NamedTemporaryFile(dir=str(tmp_dir), suffix=".png", delete=False) as f:
            f.write(image_bytes)
            tmp_path = f.name
        try:
            cmd = shlex.split(self.command) + [tmp_path]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if res.returncode != 0:
                return {"ok": False, "installed": True, "backend": self.id, "reason": f"外部反推程序出错：{res.stderr[-300:]}", "prompt": "", "tags": []}
            text = res.stdout.strip()
            return {"ok": bool(text), "installed": True, "backend": self.id, "mode": "custom", "prompt": text, "tags": [], "note": NOTE}
        except Exception as exc:
            return {"ok": False, "installed": True, "backend": self.id, "reason": str(exc), "prompt": "", "tags": []}
        finally:
            try:
                Path(tmp_path).unlink()
            except Exception:
                pass


# ---------------- 注册表 ----------------
class ReverseRegistry:
    def __init__(self, config):
        self.config = config
        self.prompters: dict[str, BasePrompter] = {
            "wd14_vit_v3": WD14OnnxPrompter(config),
            "florence2": Florence2OnnxPrompter(config),
            "external": ExternalCommandPrompter(config, config.get("generation.reverse_prompt_cmd", "")),
        }

    def configure_external(self, command: str) -> None:
        self.prompters["external"] = ExternalCommandPrompter(self.config, command)

    def backends(self) -> list[dict]:
        out = []
        for bid in BACKEND_PRIORITY:
            d = self.prompters[bid].describe()
            d["preferred"] = bid == "wd14_vit_v3"
            out.append(d)
        return out

    def default_backend(self) -> str:
        pref = str(self.config.get("reverse.backend", "auto") or "auto").lower()
        if pref in self.prompters and self.prompters[pref].describe().get("installed"):
            return pref
        for bid in BACKEND_PRIORITY:
            if self.prompters[bid].describe().get("installed"):
                return bid
        return ""

    def status(self) -> dict:
        installed = [b["id"] for b in self.backends() if b["installed"]]
        return {
            "installed": installed,
            "any_installed": bool(installed),
            "default_backend": self.default_backend(),
            "message": "" if installed else DEGRADED_MESSAGE,
            "force_cpu": True,
            "backends": self.backends(),
            "unverified": True,
        }

    def reverse(self, image_bytes: bytes, backend: str = "auto", options: dict | None = None) -> dict:
        opts = dict(options or {})
        if opts.get("threshold") is None:
            opts["threshold"] = float(self.config.get("reverse.threshold", 0.35))
        if opts.get("include_character") is None:
            opts["include_character"] = bool(self.config.get("reverse.include_character", False))
        if opts.get("max_tags") is None:
            opts["max_tags"] = int(self.config.get("reverse.max_tags", 30))
        if opts.get("force_cpu") is False and self.config.get("reverse.force_cpu", True):
            opts["force_cpu"] = True  # 配置强制 CPU 时，忽略请求里关闭 CPU 的要求
        chosen = str(backend or "auto").lower()
        if chosen in ("", "auto"):
            chosen = self.default_backend()
        meta = backfill_from_metadata(image_bytes)
        if not chosen or chosen not in self.prompters:
            return {
                "ok": False,
                "installed": False,
                "degraded": True,
                "fallback": "metadata",
                "backend": chosen,
                "message": DEGRADED_MESSAGE,
                "note": NOTE,
                "prompt": meta.get("prompt", "") or "",
                "tags": [],
                "metadata": meta,
                "unverified": True,
            }
        p = self.prompters[chosen]
        info = p.describe()
        if not info.get("installed"):
            return {
                "ok": False,
                "installed": False,
                "degraded": True,
                "fallback": "metadata",
                "backend": chosen,
                "message": DEGRADED_MESSAGE,
                "reason": info.get("status_label", ""),
                "note": NOTE,
                "prompt": meta.get("prompt", "") or "",
                "tags": [],
                "metadata": meta,
                "unverified": True,
            }
        res = p.run(image_bytes, opts)
        res["message"] = res.get("reason", "") or ("已用 " + info["name"] + " 反推（" + NOTE + "）")
        if not res.get("ok"):
            res.update({"degraded": True, "fallback": "metadata", "metadata": meta, "prompt": meta.get("prompt", "") or res.get("prompt", "")})
        res["note"] = NOTE
        res["unverified"] = True
        return res


# ---------------- 提示词润色（纯离线规则） ----------------
QUALITY_SUFFIX = {
    "realistic": "highly detailed, sharp focus, natural lighting, 85mm photo",
    "anime": "masterpiece, best quality, highly detailed, clean lineart",
    "guofeng": "traditional chinese ink painting style, elegant, detailed brushwork",
    "ecommerce": "studio product lighting, clean background, sharp product details",
    "cinematic": "cinematic lighting, film grain, dramatic composition, 35mm",
}


def polish_prompt(text: str, *, style: str = "", add_quality: bool = True) -> dict:
    """规则润色：去多余标点/空格、去重、补风格质量词；不改动原意、不联网。"""
    original = text or ""
    changes: list[str] = []
    # 全角逗号/顿号 → 半角逗号
    s = original.replace("，", ", ").replace("、", ", ").replace("；", ", ").replace(";", ",")
    if s != original:
        changes.append("统一了标点（中文逗号 → 英文逗号）")
    parts = [p.strip() for p in re.split(r"[,\n]+", s) if p.strip()]
    seen: set[str] = set()
    deduped: list[str] = []
    for p in parts:
        key = re.sub(r"\s+", " ", p.lower())
        if key in seen:
            changes.append(f"去重：{p}")
            continue
        seen.add(key)
        deduped.append(re.sub(r"\s+", " ", p))
    if not deduped and original.strip():
        deduped = [original.strip()]
    if add_quality and style in QUALITY_SUFFIX:
        for tok in QUALITY_SUFFIX[style].split(", "):
            if tok.lower() not in seen:
                deduped.append(tok)
                seen.add(tok.lower())
        changes.append(f"补充了 {style} 风格质量词")
    out = ", ".join(deduped)
    return {"ok": True, "prompt": out, "original": original, "changed": out != original, "changes": changes, "method": "rule", "offline": True}
