"""智能抠图与画布蒙版工具（v3.0.0）。

两层能力：

1. **永远可用（纯 Pillow + NumPy，不下载任何权重）**：
   羽化（高斯模糊）、反相、扩张（dilate）、腐蚀（erode）、阈值化、两蒙版合并、
   按蒙版抠成透明 PNG、计算蒙版包围盒与覆盖率。这部分沙盒里真实跑过单测。
2. **可选外部引擎（只探测 + 显式命令钩子，绝不自动下载权重）**：
   - `rembg`（代码 MIT；**默认模型已换成 BRIA RMBG-2.0（商用需付费协议）**，
     因此本工具**强制显式指定 `u2net` 或 `isnet-general-use`**（源模型 Apache-2.0，
     约 176–179MB，CPU 可用））；
   - SAM 3 / 3.1：ComfyUI 原生自 v0.20.0（`SAM3_Detect` + `Comfy-Org/sam3.1` 的
     `sam3.1_multiplex_fp16.safetensors` 1.75GB，**SAM License，非 OSI 开源，允许商用但禁军事/核/间谍/逆向**）。
     未检测到节点或权重时诚实降级，绝不返回假蒙版。
"""
from __future__ import annotations

import io
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MASK_OPS = ("feather", "invert", "dilate", "erode", "threshold", "union", "subtract")
REMBG_MODELS = [
    {"id": "u2net", "label": "u2net（通用，Apache-2.0，176MB，推荐默认）"},
    {"id": "isnet-general-use", "label": "isnet-general-use（更准，Apache-2.0，179MB，约 3 倍慢）"},
    {"id": "u2netp", "label": "u2netp（极轻，Apache-2.0）"},
    {"id": "isnet-anime", "label": "isnet-anime（二次元，Apache-2.0）"},
]
REMBG_FORBIDDEN_DEFAULT = "bria-rmbg"


class MaskError(ValueError):
    pass


# ============================================================
# 纯本地画布蒙版
# ============================================================
def load_image(data: bytes | str | Path) -> Image.Image:
    try:
        if isinstance(data, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(data)))
        else:
            img = Image.open(str(data))
        img.load()
        return img
    except Exception as exc:
        raise MaskError(f"读不到图片：{exc}") from exc


def to_mask(img: Image.Image, *, size: tuple[int, int] | None = None) -> Image.Image:
    """把任意图片/画布转成 L 模式蒙版（白=保留/重绘区）。"""
    m = img.convert("L")
    if size and m.size != size:
        m = m.resize(size, Image.LANCZOS)
    return m


def apply_mask_ops(mask: Image.Image, ops: list[dict]) -> tuple[Image.Image, list[str]]:
    """按顺序执行蒙版操作，返回 (新蒙版, 中文日志)。"""
    m = mask.convert("L")
    logs: list[str] = []
    for raw in ops or []:
        if not isinstance(raw, dict):
            continue
        op = str(raw.get("op") or raw.get("type") or "").strip()
        if op == "feather":
            r = max(0.0, float(raw.get("radius") or 0))
            if r > 0:
                m = m.filter(ImageFilter.GaussianBlur(radius=r))
                logs.append(f"羽化 radius={r}")
        elif op == "invert":
            m = Image.eval(m, lambda v: 255 - v)
            logs.append("反相")
        elif op == "dilate":
            px = max(1, int(raw.get("radius") or raw.get("px") or 1))
            m = m.filter(ImageFilter.MaxFilter(2 * px + 1))
            logs.append(f"扩张 {px}px")
        elif op == "erode":
            px = max(1, int(raw.get("radius") or raw.get("px") or 1))
            m = m.filter(ImageFilter.MinFilter(2 * px + 1))
            logs.append(f"腐蚀 {px}px")
        elif op == "threshold":
            t = max(0, min(255, int(raw.get("value") or 128)))
            m = m.point(lambda v: 255 if v >= t else 0)
            logs.append(f"阈值 {t}")
        elif op in ("union", "subtract"):
            other = raw.get("with_image") or raw.get("path")
            if not other:
                raise MaskError(f"{op} 需要 with_image（另一张蒙版路径）")
            other_mask = to_mask(load_image(other), size=m.size)
            a = np.asarray(m, dtype=np.int16)
            b = np.asarray(other_mask, dtype=np.int16)
            arr = np.maximum(a, b) if op == "union" else np.clip(a - b, 0, 255)
            m = Image.fromarray(arr.astype(np.uint8), mode="L")
            logs.append("合并两张蒙版" if op == "union" else "从第一张里减去第二张")
        else:
            raise MaskError(f"不支持的蒙版操作：{op}（可用：{'、'.join(MASK_OPS)}）")
    return m, logs


def mask_stats(mask: Image.Image) -> dict:
    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    total = int(arr.size) or 1
    on = int((arr > 127).sum())
    box = None
    if on:
        ys, xs = np.where(arr > 127)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return {
        "coverage": round(on / total, 4),
        "pixels_on": on,
        "pixels_total": total,
        "bbox": box,
    }


def cutout(image: Image.Image, mask: Image.Image, *, feather: float = 0.0, invert: bool = False) -> Image.Image:
    """按蒙版把图抠成透明 PNG（白色=保留）。"""
    img = image.convert("RGBA")
    m = to_mask(mask, size=img.size)
    if invert:
        m = Image.eval(m, lambda v: 255 - v)
    if feather and feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius=float(feather)))
    img.putalpha(m)
    return img


def preview_checkerboard(img: Image.Image, size: int = 16) -> Image.Image:
    """给透明图铺棋盘格背景，便于预览（输出仍是 RGB 预览图）。"""
    base = Image.new("RGB", img.size, (255, 255, 255))
    d = ImageDraw.Draw(base)
    for y in range(0, img.size[1], size):
        for x in range(0, img.size[0], size):
            if (x // size + y // size) % 2 == 0:
                d.rectangle([x, y, x + size - 1, y + size - 1], fill=(214, 214, 214))
    base.paste(img, (0, 0), img)
    return base


def process_canvas(
    image_bytes: bytes,
    *,
    mask_bytes: bytes | None = None,
    ops: list[dict] | None = None,
    feather: float = 0.0,
    invert: bool = False,
    mode: str = "cutout",
) -> dict:
    """画布蒙版一站式：图片 + 可选蒙版 + 操作 → 透明 PNG（base64 可直接回前端预览）。"""
    img = load_image(image_bytes)
    if mask_bytes:
        mask = to_mask(load_image(mask_bytes), size=img.size)
    else:
        # 没有蒙版：整张保留（便于先羽化/反相尝试）
        mask = Image.new("L", img.size, 255)
    if ops:
        mask, logs = apply_mask_ops(mask, ops)
    else:
        logs = []
    if feather and feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=float(feather)))
        logs.append(f"羽化 radius={feather}")
    if invert:
        mask = Image.eval(mask, lambda v: 255 - v)
        logs.append("反相")
    stats = mask_stats(mask)
    out = cutout(img, mask) if mode != "mask" else mask.convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    raw = buf.getvalue()
    import base64

    return {
        "ok": True,
        "mode": mode,
        "logs": logs,
        "stats": stats,
        "png_bytes": raw,
        "png_b64": base64.b64encode(raw).decode("ascii"),
        "width": out.size[0],
        "height": out.size[1],
        "note": "纯本地 Pillow/NumPy 实现，不下载任何权重；未使用 AI 抠图模型时边缘质量取决于你画的蒙版。",
    }


# ============================================================
# 可选外部引擎（只探测，不自动下载）
# ============================================================
class MattingService:
    def __init__(
        self,
        config=None,
        *,
        run_fn: Callable | None = None,
        comfy_caps_fn: Callable[[], dict] | None = None,
    ):
        self.config = config
        self.run_fn = run_fn
        self.comfy_caps_fn = comfy_caps_fn

    def _cfg(self, dotted: str, default: Any = "") -> Any:
        if self.config is None:
            return default
        try:
            v = self.config.get(dotted, default)
        except Exception:
            return default
        return default if v is None else v

    def _run(self, cmd: list[str], timeout: float = 600.0) -> dict:
        if self.run_fn is not None:
            try:
                res = self.run_fn(cmd, timeout)
            except TypeError:
                res = self.run_fn(cmd)
            return res if isinstance(res, dict) else {"returncode": -1, "stdout": "", "stderr": "run_fn 异常"}
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return {"returncode": r.returncode, "stdout": r.stdout or "", "stderr": (r.stderr or "")[-3000:]}
        except FileNotFoundError:
            return {"returncode": -1, "stdout": "", "stderr": "找不到可执行文件"}
        except subprocess.TimeoutExpired:
            return {"returncode": -2, "stdout": "", "stderr": "超时"}

    def status(self) -> dict:
        py = str(self._cfg("matting.rembg_python", "") or "")
        py_ok = bool(py and (Path(py).exists() or shutil.which(py)))
        sam_model = str(self._cfg("matting.sam3_model", "sam3.1_multiplex_fp16.safetensors") or "")
        caps = {}
        try:
            caps = (self.comfy_caps_fn or (lambda: {}))() or {}
        except Exception:
            caps = {}
        return {
            "canvas": {
                "id": "canvas",
                "name": "画布蒙版（纯 Pillow/NumPy）",
                "available": True,
                "license": "本工作台 MIT",
                "note": "羽化/反相/扩张/腐蚀/阈值/合并，永远可用，不下载权重",
            },
            "rembg": {
                "id": "rembg",
                "name": "rembg（CPU ONNX 抠图）",
                "available": py_ok,
                "python": py,
                "license": "代码 MIT；u2net/isnet 源模型 Apache-2.0；⚠ 默认 bria-rmbg 商用需付费，本工具已强制不用默认模型",
                "models": REMBG_MODELS,
                "note": "" if py_ok else "未设置 matting.rembg_python（指向装好 rembg[cpu] 的 python.exe）",
                "doc": "https://pypi.org/project/rembg/",
            },
            "sam3_comfy": {
                "id": "sam3_comfy",
                "name": "SAM 3（ComfyUI 原生 SAM3_Detect）",
                "available": bool(caps.get("sam3")),
                "model": sam_model,
                "license": "SAM License（非 OSI 开源；允许商用，禁军事/核/间谍/逆向工程，Meta 可改条款）",
                "note": "" if caps.get("sam3") else "未检测到 ComfyUI 的 SAM3_Detect 节点（需 ComfyUI ≥ v0.20.0）",
                "doc": "https://docs.comfy.org/tutorials/utility/video-segment-sam3",
            },
            "comfy_caps": caps,
            "unverified": True,
        }

    def remove_background(
        self,
        image_bytes: bytes,
        *,
        model: str = "u2net",
        out_path: str | Path | None = None,
        timeout: float = 600.0,
    ) -> dict:
        st = self.status()["rembg"]
        if not st["available"]:
            return {
                "ok": False,
                "degraded": True,
                "engine": "rembg",
                "error": "未安装 rembg（未设置 matting.rembg_python）",
                "how_to": [
                    "另建环境：pip install \"rembg[cpu,cli]\"（Python ≥3.12）",
                    "在设置里把 matting.rembg_python 指向该环境的 python.exe",
                    "首次运行会下载模型（u2net 约 176MB）；工作台不会替你下载",
                ],
                "fallback": "画布蒙版（feather/invert/dilate/erode）仍然可用",
            }
        if not model or model == REMBG_FORBIDDEN_DEFAULT:
            model = "u2net"
        if model not in [m["id"] for m in REMBG_MODELS]:
            return {"ok": False, "degraded": True, "engine": "rembg", "error": f"不支持的 rembg 模型：{model}（用 {'、'.join(m['id'] for m in REMBG_MODELS)}）"}
        py = str(self._cfg("matting.rembg_python", "") or "")
        work = Path(out_path) if out_path else Path(self._cfg("paths.temp_dir", ".") or ".") / "matting"
        work = work if work.suffix == "" else work.parent
        work.mkdir(parents=True, exist_ok=True)
        stem = uuid.uuid4().hex[:8]
        src = work / f"in_{stem}.png"
        dst = work / f"out_{stem}.png"
        src.write_bytes(image_bytes)
        cmd = [py, "-m", "rembg", "i", "-m", model, str(src), str(dst)]
        res = self._run(cmd, timeout)
        if res.get("returncode") != 0 or not dst.exists() or dst.stat().st_size < 100:
            return {
                "ok": False,
                "degraded": True,
                "engine": "rembg",
                "model": model,
                "error": f"rembg 运行失败（退出码 {res.get('returncode')}）：{(res.get('stderr') or '')[-500:]}",
                "command": " ".join(cmd),
            }
        data = dst.read_bytes()
        return {
            "ok": True,
            "engine": "rembg",
            "model": model,
            "png_bytes": data,
            "path": str(dst),
            "note": f"rembg + {model}（源模型 Apache-2.0）真实执行；未在本沙盒跑过真实权重。",
            "unverified": True,
        }

    def sam3_hint(self) -> dict:
        st = self.status()["sam3_comfy"]
        return {
            "ok": False,
            "degraded": not st["available"],
            "engine": "sam3_comfy",
            "available": st["available"],
            "error": "" if st["available"] else st["note"],
            "how_to": [
                "ComfyUI 升到 ≥ v0.20.0（SAM3 原生节点，PR #13408）",
                "下载 Comfy-Org/sam3.1 的 sam3.1_multiplex_fp16.safetensors（1.75GB）放 ComfyUI/models/checkpoints/",
                "工作流：CheckpointLoaderSimple → CLIPTextEncode（如 cat:3）→ SAM3_Detect",
                "许可：SAM License（非 OSI 开源；允许商用，禁军事/核/间谍/逆向工程）",
            ],
            "note": "本工作台不自动下载 SAM 3 权重；检测到节点后可在 ComfyUI 原生界面直接用（工作台只做能力提示）。",
        }
