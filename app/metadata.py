"""拖图复刻：解析 ComfyUI PNG metadata（prompt / workflow）、A1111 parameters、Civitai 元数据，回填参数。"""
from __future__ import annotations

import io
import json
import re
from typing import Any

try:
    from PIL import Image  # type: ignore

    _HAS_PIL = True
except Exception:  # pragma: no cover
    Image = None
    _HAS_PIL = False


def read_png_text_chunks(data: bytes) -> dict[str, str]:
    """不依赖 PIL，直接读 PNG 的 tEXt / iTXt / zTXt 文本块（PIL 不可用时兜底）。"""
    out: dict[str, str] = {}
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return out
    pos = 8
    import struct
    import zlib

    n = len(data)
    while pos + 8 <= n:
        try:
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8]
            chunk = data[pos + 8 : pos + 8 + length]
            pos += 12 + length
        except Exception:
            break
        if ctype == b"tEXt":
            key, _, val = chunk.partition(b"\x00")
            out[key.decode("latin-1", "ignore")] = val.decode("utf-8", "replace")
        elif ctype == b"iTXt":
            parts = chunk.split(b"\x00", 5)
            if len(parts) == 6:
                key = parts[0].decode("latin-1", "ignore")
                comp_flag = parts[1][:1]
                body = parts[5]
                if comp_flag == b"\x01":
                    try:
                        body = zlib.decompress(body)
                    except Exception:
                        pass
                out[key] = body.decode("utf-8", "replace")
        elif ctype == b"zTXt":
            key, _, rest = chunk.partition(b"\x00")
            if rest[:1] == b"\x00":
                try:
                    out[key.decode("latin-1", "ignore")] = zlib.decompress(rest[1:]).decode("utf-8", "replace")
                except Exception:
                    pass
        elif ctype == b"IEND":
            break
    return out


def read_image_metadata(data: bytes) -> dict[str, str]:
    """返回图片内嵌的文本元数据字典（key 小写化保留原 key）。"""
    meta: dict[str, str] = {}
    if _HAS_PIL:
        try:
            img = Image.open(io.BytesIO(data))
            for k, v in (img.info or {}).items():
                if isinstance(v, str):
                    meta[k] = v
            exif = None
            try:
                exif = img.getexif()
            except Exception:
                exif = None
            if exif:
                for tag_id, name in ((0x9286, "UserComment"), (0x010E, "ImageDescription"), (0x013B, "Artist"), (0x8298, "Copyright")):
                    try:
                        val = exif.get(tag_id)
                        if isinstance(val, bytes):
                            val = val.decode("utf-8", "replace").strip("\x00")
                        if val and name not in meta:
                            meta[name] = str(val)
                    except Exception:
                        pass
            mp = getattr(img, "text", None)
            if isinstance(mp, dict):
                for k, v in mp.items():
                    meta.setdefault(k, v)
        except Exception:
            pass
    if not meta or "prompt" not in meta:
        for k, v in read_png_text_chunks(data).items():
            meta.setdefault(k, v)
    return meta


def parse_a1111_parameters(text: str) -> dict:
    """解析 A1111 / WebUI 的 `parameters` 文本块。"""
    result: dict[str, Any] = {
        "prompt": "",
        "negative": "",
        "steps": None,
        "sampler": None,
        "scheduler": None,
        "cfg": None,
        "seed": None,
        "width": None,
        "height": None,
        "model": None,
        "loras": [],
        "raw": text,
    }
    if not text:
        return result
    lines = [l.rstrip() for l in text.replace("\r\n", "\n").split("\n")]
    param_line = ""
    idx = None
    for i in range(len(lines) - 1, -1, -1):
        if re.search(r"(^|,\s*)Steps:\s*\d+", lines[i]):
            param_line = lines[i]
            idx = i
            break
    head = lines[:idx] if idx is not None else lines
    neg_idx = None
    for i, l in enumerate(head):
        if l.startswith("Negative prompt:"):
            neg_idx = i
            break
    if neg_idx is not None:
        result["prompt"] = "\n".join(head[:neg_idx]).strip()
        result["negative"] = "\n".join([head[neg_idx].split(":", 1)[1].strip()] + head[neg_idx + 1 :]).strip()
    else:
        result["prompt"] = "\n".join(head).strip()
    if param_line:
        for part in [p.strip() for p in param_line.split(",")]:
            if ":" not in part:
                continue
            k, _, v = part.partition(":")
            k, v = k.strip().lower(), v.strip()
            if k == "steps" and v.isdigit():
                result["steps"] = int(v)
            elif k == "sampler":
                result["sampler"] = v
            elif k == "schedule type":
                result["scheduler"] = v
            elif k == "cfg scale":
                try:
                    result["cfg"] = float(v)
                except ValueError:
                    pass
            elif k == "seed" and v.lstrip("-").isdigit():
                result["seed"] = int(v)
            elif k == "size" and "x" in v:
                try:
                    w, h = v.lower().split("x")
                    result["width"], result["height"] = int(w), int(h)
                except ValueError:
                    pass
            elif k == "model":
                result["model"] = v
    result["loras"] = re.findall(r"<lora:([^:>]+)(?::([0-9.]+))?[^>]*>", result["prompt"])
    result["loras"] = [{"name": n, "strength": float(s) if s else 1.0} for n, s in result["loras"]]
    return result


def _strip_loras(text: str) -> str:
    return re.sub(r"\s*<lora:[^>]+>\s*", " ", text or "").strip()


def parse_comfy_prompt(prompt: object) -> dict:
    """从 ComfyUI API 格式 prompt（dict 或 JSON 字符串）里提取常用参数。"""
    if isinstance(prompt, str):
        try:
            prompt = json.loads(prompt)
        except Exception:
            return {}
    if not isinstance(prompt, dict):
        return {}
    out: dict[str, Any] = {
        "model": None,
        "loras": [],
        "steps": None,
        "cfg": None,
        "sampler": None,
        "scheduler": None,
        "seed": None,
        "width": None,
        "height": None,
        "denoise": None,
        "prompt": "",
        "negative": "",
        "unet": None,
        "clip": None,
        "vae": None,
        "upscale_model": None,
        "images": [],
    }
    nodes = {k: v for k, v in prompt.items() if isinstance(v, dict)}
    by_cls: dict[str, list[tuple[str, dict]]] = {}
    for nid, n in nodes.items():
        by_cls.setdefault(n.get("class_type", ""), []).append((nid, n))

    def first_input(cls: str, field: str):
        for _, n in by_cls.get(cls, []):
            if field in n.get("inputs", {}):
                return n["inputs"][field]
        return None

    out["model"] = first_input("CheckpointLoaderSimple", "ckpt_name")
    out["unet"] = first_input("UNETLoader", "unet_name")
    out["clip"] = first_input("CLIPLoader", "clip_name")
    out["vae"] = first_input("VAELoader", "vae_name")
    out["upscale_model"] = first_input("UpscaleModelLoader", "model_name")
    for _, n in by_cls.get("LoraLoader", []) + by_cls.get("LoraLoaderModelOnly", []):
        inp = n.get("inputs", {})
        if inp.get("lora_name"):
            out["loras"].append({"name": inp["lora_name"], "strength": inp.get("strength_model", 1.0)})
    ks = None
    for cls in ("KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced"):
        if by_cls.get(cls):
            ks = by_cls[cls][0][1]
            break
    if ks:
        inp = ks.get("inputs", {})
        out["steps"] = inp.get("steps")
        out["cfg"] = inp.get("cfg")
        out["sampler"] = inp.get("sampler_name")
        out["scheduler"] = inp.get("scheduler")
        out["seed"] = inp.get("seed") if inp.get("seed") is not None else inp.get("noise_seed")
        out["denoise"] = inp.get("denoise")
    elif by_cls.get("CFGGuider"):
        out["cfg"] = by_cls["CFGGuider"][0][1].get("inputs", {}).get("cfg")
    if by_cls.get("Flux2Scheduler"):
        out["steps"] = by_cls["Flux2Scheduler"][0][1].get("inputs", {}).get("steps")
        out["scheduler"] = "Flux2Scheduler"
    if by_cls.get("KSamplerSelect"):
        out["sampler"] = by_cls["KSamplerSelect"][0][1].get("inputs", {}).get("sampler_name")
    if by_cls.get("RandomNoise"):
        out["seed"] = by_cls["RandomNoise"][0][1].get("inputs", {}).get("noise_seed")
    for cls in ("EmptyLatentImage", "EmptyFlux2LatentImage", "EmptySD3LatentImage"):
        if by_cls.get(cls):
            inp = by_cls[cls][0][1].get("inputs", {})
            out["width"], out["height"] = inp.get("width"), inp.get("height")
            break
    for _, n in by_cls.get("SaveImage", []):
        out["images"].append(n.get("inputs", {}).get("filename_prefix"))
    # 正向/负向提示词：找 KSampler 的 positive/negative 引到哪个 CLIPTextEncode
    def resolve_text(ref):
        if isinstance(ref, list) and len(ref) == 2 and str(ref[0]) in nodes:
            n = nodes[str(ref[0])]
            if n.get("class_type") == "CLIPTextEncode":
                t = n.get("inputs", {}).get("text", "")
                return _strip_loras(t) if isinstance(t, str) else ""
        return ""

    if ks:
        out["prompt"] = resolve_text(ks.get("inputs", {}).get("positive"))
        out["negative"] = resolve_text(ks.get("inputs", {}).get("negative"))
    if not out["prompt"]:
        for _, n in by_cls.get("CLIPTextEncode", []):
            t = n.get("inputs", {}).get("text", "")
            if isinstance(t, str) and t and t != out["negative"]:
                out["prompt"] = _strip_loras(t)
                break
    return out


def parse_civitai_metadata(meta: dict[str, str]) -> dict:
    """Civitai 写在 PNG 的 `Comment`/`civitai` 字段（JSON）。"""
    for key in ("civitai", "Civitai", "Comment", "comment"):
        raw = meta.get(key)
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and any(k in obj for k in ("prompt", "negativePrompt", "steps", "civitaiResources", "resources")):
            resources = obj.get("civitaiResources") or obj.get("resources") or []
            return {
                "prompt": obj.get("prompt", ""),
                "negative": obj.get("negativePrompt", ""),
                "steps": obj.get("steps"),
                "cfg": obj.get("cfgScale"),
                "sampler": obj.get("sampler"),
                "scheduler": obj.get("scheduler"),
                "seed": obj.get("seed"),
                "width": obj.get("width"),
                "height": obj.get("height"),
                "model": obj.get("Model") or obj.get("model"),
                "loras": [r for r in resources if isinstance(r, dict) and str(r.get("type", "")).lower() == "lora"],
                "resources": resources,
            }
    return {}


def backfill_from_metadata(data: bytes) -> dict:
    """主入口：解析图片字节 → 回填参数 + 缺失模型清单。"""
    meta = read_image_metadata(data)
    result: dict[str, Any] = {
        "format": "none",
        "prompt": "",
        "negative": "",
        "steps": None,
        "cfg": None,
        "sampler": None,
        "scheduler": None,
        "seed": None,
        "width": None,
        "height": None,
        "denoise": None,
        "model": None,
        "unet": None,
        "clip": None,
        "vae": None,
        "loras": [],
        "required_models": [],
        "workflow": None,
        "raw_keys": sorted(meta.keys()),
    }
    if not meta:
        return result

    if meta.get("prompt"):
        c = parse_comfy_prompt(meta["prompt"])
        if c:
            result.update({k: v for k, v in c.items() if v not in (None, "", [])})
            result["format"] = "comfyui"
    if meta.get("parameters") and result["format"] == "none":
        a = parse_a1111_parameters(meta["parameters"])
        result.update({k: v for k, v in a.items() if v not in (None, "", []) and k != "raw"})
        result["format"] = "a1111"
    civ = parse_civitai_metadata(meta)
    if civ:
        for k, v in civ.items():
            if v not in (None, "", []):
                result[k] = v
        if result["format"] == "none":
            result["format"] = "civitai"
        elif civ.get("prompt") and not result["prompt"]:
            result["prompt"] = civ["prompt"]
    if meta.get("workflow"):
        try:
            result["workflow"] = json.loads(meta["workflow"]) if isinstance(meta["workflow"], str) else meta["workflow"]
        except Exception:
            result["workflow"] = None
    # 缺失模型清单
    req: list[dict] = []
    if result.get("model"):
        req.append({"name": result["model"], "type": "checkpoint"})
    if result.get("unet"):
        req.append({"name": result["unet"], "type": "diffusion_models"})
    if result.get("clip"):
        req.append({"name": result["clip"], "type": "text_encoders"})
    if result.get("vae"):
        req.append({"name": result["vae"], "type": "vae"})
    for l in result.get("loras") or []:
        name = (l.get("name") or l.get("modelName") or l.get("model")) if isinstance(l, dict) else str(l)
        if name:
            req.append({"name": name, "type": "loras"})
    if result.get("upscale_model"):
        req.append({"name": result["upscale_model"], "type": "upscale_models"})
    result["required_models"] = req
    return result


class ReversePromptService:
    """反推提示词：明确标注「近似反推，非原始提示词」。未配置本地反推模型时返回不可用说明。"""

    NOTE = "近似反推，非原始提示词"

    def __init__(self, command: str = ""):
        self.command = command or ""

    @property
    def available(self) -> bool:
        return bool(self.command)

    def describe(self) -> dict:
        return {
            "available": self.available,
            "note": self.NOTE,
            "reason": "" if self.available else "本机尚未配置本地反推模型（如 CLIP Interrogator / BLIP；8GB 显存建议用 WRONG 或 WD14 标签器）。可先用「复刻参数」功能。",
        }

    def reverse(self, image_bytes: bytes, tmp_dir) -> dict:
        if not self.available:
            return {"ok": False, "available": False, "note": self.NOTE, "reason": self.describe()["reason"], "prompt": ""}
        import subprocess, tempfile, os, shlex

        with tempfile.NamedTemporaryFile(dir=str(tmp_dir), suffix=".png", delete=False) as f:
            f.write(image_bytes)
            tmp_path = f.name
        try:
            cmd = shlex.split(self.command) + [tmp_path]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if res.returncode != 0:
                return {"ok": False, "available": True, "note": self.NOTE, "reason": f"反推程序出错：{res.stderr[-300:]}", "prompt": ""}
            return {"ok": True, "available": True, "note": self.NOTE, "prompt": res.stdout.strip(), "reason": ""}
        except Exception as exc:
            return {"ok": False, "available": True, "note": self.NOTE, "reason": str(exc), "prompt": ""}
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
