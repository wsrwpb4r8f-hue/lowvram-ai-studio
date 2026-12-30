"""LoRA 视觉卡片库（只读扫描，绝不移动/删除/改名/覆盖用户文件）。

- 只读 safetensors 头部 JSON（前 8 字节小端 u64 = 头长），不加载权重、不需要 torch。
- 触发词优先级（第三轮调研 2026-12-30）：
  1. `<file>.civitai.info` 的 `trainedWords`
  2. `<file>.json`（A1111 LoRA 元数据）的 `activation text`
  3. `__metadata__.ss_activation_tags`
  4. `__metadata__.ss_tag_frequency`（Kohya：{folder: {tag: count}} 取高频、排除通用词）
  5. `modelspec.tags` / `ssmd_keywords`
- 底模架构：`ss_base_model_version` / `modelspec.architecture` / `ss_sd_model_name` / 文件名 / 张量键名。
- 侧车：`<name>.civitai.info`、`<name>.json`、`<name>.sha256`、预览 `<name>.preview.png|jpg|webp` 与 `<name>.png|jpg|webp`。
- 用户偏好（收藏/分类/推荐权重/备注）只写入 工作台数据目录/lora_library.json，不回写 LoRA 目录。
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
from pathlib import Path
from typing import Any

MAX_HEADER_BYTES = 64 * 1024 * 1024  # 头部上限 64MB，防坏文件

COMMON_TAGS_TO_IGNORE = {
    "1girl", "1boy", "2girls", "2boys", "solo", "man", "woman", "girl", "boy", "simple background",
    "monochrome", "greyscale", "greyscale", "white background", "looking at viewer", "smile",
    "multiple girls", "multiple boys", "male focus", "female", "character", "style", "anime",
}

ARCH_LABELS = {
    "sdxl": "SDXL",
    "flux2_klein": "FLUX.2 klein",
    "flux1": "FLUX.1",
    "zimage": "Z-Image",
    "sd15": "SD 1.5",
    "unknown": "未知（请在 Civitai 页面核对底模）",
}

# 每个生图引擎能接受的 LoRA 架构
ENGINE_COMPAT = {
    "sdxl": {"sdxl"},
    "flux2_klein": {"flux2_klein"},
}

ENGINE_LABELS = {"sdxl": "SDXL 底模", "flux2_klein": "FLUX.2 klein 底模"}

PREVIEW_EXTS = (".png", ".jpg", ".jpeg", ".webp")


# ---------------- safetensors 头部 ----------------
def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """返回 {'metadata': {..}, 'tensor_keys': [...], 'ok': bool, 'error': str}。只读前几十 KB~几 MB。"""
    p = Path(path)
    try:
        size = p.stat().st_size
        if size < 10:
            return {"metadata": {}, "tensor_keys": [], "ok": False, "error": "文件太小"}
        with open(p, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return {"metadata": {}, "tensor_keys": [], "ok": False, "error": "头部不完整"}
            header_len = struct.unpack("<Q", raw)[0]
            if header_len <= 0 or header_len > MAX_HEADER_BYTES or header_len + 8 > size:
                return {"metadata": {}, "tensor_keys": [], "ok": False, "error": "头部长度异常（文件可能损坏或不是 safetensors）"}
            header = json.loads(f.read(header_len).decode("utf-8", "replace"))
        if not isinstance(header, dict):
            return {"metadata": {}, "tensor_keys": [], "ok": False, "error": "头部不是 JSON 对象"}
        meta = header.get("__metadata__") or {}
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        keys = [k for k in header.keys() if k != "__metadata__"]
        return {"metadata": meta if isinstance(meta, dict) else {}, "tensor_keys": keys[:4000], "tensor_count": len(keys), "ok": True, "error": ""}
    except FileNotFoundError:
        return {"metadata": {}, "tensor_keys": [], "ok": False, "error": "文件不存在"}
    except Exception as exc:
        return {"metadata": {}, "tensor_keys": [], "ok": False, "error": f"读取头部失败：{exc}"}


def parse_tag_frequency(raw: Any) -> list[tuple[str, int]]:
    """解析 Kohya ss_tag_frequency：{folder: {tag: count}}（或 JSON 字符串）→ [(tag, count)] 按计数降序。"""
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except Exception:
            return []
    agg: dict[str, int] = {}
    if not isinstance(data, dict):
        return []
    for folder, tags in data.items():
        if not isinstance(tags, dict):
            continue
        for tag, cnt in tags.items():
            try:
                agg[str(tag).strip()] = agg.get(str(tag).strip(), 0) + int(cnt)
            except Exception:
                continue
    return sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))


def triggers_from_tag_frequency(raw: Any, *, top: int = 8) -> list[str]:
    freq = parse_tag_frequency(raw)
    if not freq:
        return []
    out: list[str] = []
    # 先排除通用词，拿最高频的前几个
    for tag, _cnt in freq:
        t = tag.replace("_", " ").strip()
        if not t or t.lower() in COMMON_TAGS_TO_IGNORE:
            continue
        if t not in out:
            out.append(t)
        if len(out) >= top:
            break
    return out


# ---------------- 架构判定 ----------------
def infer_architecture(meta: dict, filename: str = "", tensor_keys: list[str] | None = None) -> dict[str, Any]:
    """返回 {'arch': 'sdxl'|'flux2_klein'|'flux1'|'zimage'|'sd15'|'unknown', 'label', 'confidence', 'evidence'}。"""
    evidence: list[str] = []

    def _check(text: str, source: str) -> str | None:
        t = (text or "").lower()
        if not t:
            return None
        if any(k in t for k in ("flux.2", "flux2", "flux-2", "klein")):
            evidence.append(f"{source}={text}")
            return "flux2_klein"
        if "z-image" in t or "zimage" in t or "z_image" in t:
            evidence.append(f"{source}={text}")
            return "zimage"
        if any(k in t for k in ("sdxl", "sd_xl", "sd-xl", "xl_base", "illustrious", "pony", "noobai", "animagine")):
            evidence.append(f"{source}={text}")
            return "sdxl"
        if any(k in t for k in ("sd_v1", "sd_v2", "sd15", "v1-5", "stable-diffusion-v1")):
            evidence.append(f"{source}={text}")
            return "sd15"
        if "flux" in t:
            evidence.append(f"{source}={text}")
            return "flux1"
        return None

    # 1) 明确的元数据字段
    for key in ("modelspec.architecture", "ss_base_model_version", "ss_sd_model_name", "ss_base_model", "ss_version", "modelspec.title"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            r = _check(val, key)
            if r:
                return {"arch": r, "label": ARCH_LABELS[r], "confidence": "high", "evidence": evidence}
    # 2) 文件名
    r = _check(Path(filename).stem, "文件名")
    if r:
        return {"arch": r, "label": ARCH_LABELS[r], "confidence": "medium", "evidence": evidence}
    # 3) 张量键名（粗略）
    keys = tensor_keys or []
    sample = " ".join(keys[:50]).lower()
    if sample:
        if "double_blocks" in sample or "single_blocks" in sample:
            evidence.append("张量键含 double_blocks/single_blocks")
            return {"arch": "flux1", "label": ARCH_LABELS["flux1"], "confidence": "low", "evidence": evidence}
        if "transformer_blocks" in sample and "lora" in sample:
            evidence.append("张量键含 transformer_blocks/lora")
            return {"arch": "flux1", "label": ARCH_LABELS["flux1"], "confidence": "low", "evidence": evidence}
        if "input_blocks" in sample or "output_blocks" in sample or "down_blocks" in sample:
            evidence.append("张量键含 UNet input/output/down_blocks（SD1.5 或 SDXL 需再看）")
            return {"arch": "sdxl", "label": ARCH_LABELS["sdxl"], "confidence": "low", "evidence": evidence}
    return {"arch": "unknown", "label": ARCH_LABELS["unknown"], "confidence": "none", "evidence": evidence}


# ---------------- 侧车文件 ----------------
def _read_json(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def find_preview(path: Path) -> Path | None:
    """WebUI 约定：<name>.png 优先，其次 <name>.preview.png / .jpg / .webp 等。"""
    stem = path.with_suffix("")
    cands = [path.with_suffix(ext) for ext in PREVIEW_EXTS]  # 同名图（如 xxx.png）
    cands += [stem.with_name(stem.name + ".preview" + ext) for ext in PREVIEW_EXTS]
    for c in cands:
        try:
            if c.exists() and c.is_file() and c.resolve() != path.resolve():
                return c
        except OSError:
            continue
    return None


def read_sidecars(path: Path) -> dict[str, Any]:
    stem = path.with_suffix("")
    out: dict[str, Any] = {"civitai_info": None, "a1111_json": None, "sha256_file": "", "preview": None, "civitai_path": "", "json_path": ""}
    ci = stem.with_name(stem.name + ".civitai.info")
    if ci.exists():
        out["civitai_info"] = _read_json(ci)
        out["civitai_path"] = str(ci)
    aj = path.with_suffix(".json")
    if not aj.exists():
        aj = stem.with_name(stem.name + ".json")
    if aj.exists():
        out["a1111_json"] = _read_json(aj)
        out["json_path"] = str(aj)
    sh = stem.with_name(stem.name + ".sha256")
    if sh.exists():
        try:
            txt = sh.read_text(encoding="utf-8", errors="ignore").strip().split()
            out["sha256_file"] = txt[0].lower() if txt else ""
        except Exception:
            pass
    pv = find_preview(path)
    out["preview"] = str(pv) if pv else ""
    return out


def extract_triggers(meta: dict, sidecars: dict[str, Any]) -> tuple[list[str], str]:
    """按优先级提取触发词，返回 (triggers, source)。"""
    ci = sidecars.get("civitai_info") or {}
    tw = ci.get("trainedWords") if isinstance(ci, dict) else None
    if isinstance(tw, list) and [str(x).strip() for x in tw if str(x).strip()]:
        return _uniq([str(x).strip() for x in tw]), "civitai.info: trainedWords"
    aj = sidecars.get("a1111_json") or {}
    if isinstance(aj, dict):
        act = aj.get("activation text") or aj.get("activation_text") or aj.get("activationText")
        if isinstance(act, str) and act.strip():
            return _uniq([t.strip() for t in re.split(r"[,\n]", act) if t.strip()]), "A1111 .json: activation text"
        if isinstance(act, list) and act:
            return _uniq([str(t).strip() for t in act if str(t).strip()]), "A1111 .json: activation text"
    act_tags = meta.get("ss_activation_tags")
    if isinstance(act_tags, str) and act_tags.strip():
        return _uniq([t.strip() for t in re.split(r"[,\n]", act_tags) if t.strip()]), "safetensors: ss_activation_tags"
    if meta.get("ss_tag_frequency"):
        trig = triggers_from_tag_frequency(meta.get("ss_tag_frequency"))
        if trig:
            return trig, "safetensors: ss_tag_frequency（高频训练标签，仅供参考）"
    for key in ("modelspec.tags", "ssmd_keywords", "ssmd_tags"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return _uniq([t.strip() for t in re.split(r"[,\n]", val) if t.strip()])[:8], f"safetensors: {key}"
        if isinstance(val, list) and val:
            return _uniq([str(t).strip() for t in val if str(t).strip()])[:8], f"safetensors: {key}"
    return [], ""


def _uniq(items: list[str]) -> list[str]:
    out: list[str] = []
    for x in items:
        if x and x not in out:
            out.append(x)
    return out


# ---------------- 库 ----------------
class LoraLibrary:
    """扫描、卡片、收藏/分类/推荐权重（只读用户文件）。"""

    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config.data_dir)
        self.prefs_path = self.data_dir / "lora_library.json"
        self.prefs: dict[str, dict] = {}
        self._cache: dict[str, dict] = {}
        self._index: dict[str, str] = {}  # lid -> rel_path
        self._load_prefs()

    # ---------- 路径 ----------
    @property
    def loras_dir(self) -> Path:
        explicit = self.config.get("paths.loras_dir", "")
        if explicit:
            return Path(explicit)
        return Path(self.config.get("paths.models_root", "")) / "loras"

    def rel_of(self, path: str | Path) -> str:
        p = Path(path).resolve()
        root = self.loras_dir.resolve()
        try:
            return str(p.relative_to(root)).replace("\\", "/")
        except Exception:
            return p.name

    def abs_of(self, rel: str) -> Path:
        root = self.loras_dir.resolve()
        p = (root / rel).resolve()
        if p != root and root not in p.parents:
            raise ValueError("路径越界")
        return p

    @staticmethod
    def lid_for(rel: str) -> str:
        return hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]

    # ---------- 偏好（写数据目录，不碰 LoRA 目录） ----------
    def _load_prefs(self) -> None:
        if self.prefs_path.exists():
            try:
                obj = json.loads(self.prefs_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    self.prefs = obj.get("items") if isinstance(obj.get("items"), dict) else obj
            except Exception:
                self.prefs = {}

    def _save_prefs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.prefs_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": self.prefs, "updated_at": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.prefs_path)

    # ---------- 扫描 ----------
    def scan(self, *, force: bool = False) -> dict:
        root = self.loras_dir
        cards: list[dict] = []
        errors: list[dict] = []
        index: dict[str, str] = {}
        if not root.exists():
            self._index = {}
            return {"items": [], "loras_dir": str(root), "exists": False, "count": 0, "errors": [], "note": "LoRA 目录不存在（只读扫描，不会自动创建或改动它）"}
        n = 0
        for p in sorted(root.rglob("*.safetensors")):
            try:
                if not p.is_file():
                    continue
                rel = self.rel_of(p)
                lid = self.lid_for(rel)
                index[lid] = rel
                st = p.stat()
                key = f"{rel}:{st.st_size}:{int(st.st_mtime)}"
                cached = self._cache.get(key)
                if cached and not force:
                    card = dict(cached)
                else:
                    card = self._build_card(p, rel, lid, st.st_size, st.st_mtime)
                    self._cache[key] = card
                card = dict(card)
                card.update(self._apply_prefs(card))
                cards.append(card)
                n += 1
                if n >= 3000:
                    errors.append({"error": "文件超过 3000 个，已截断扫描"})
                    break
            except Exception as exc:
                errors.append({"path": str(p), "error": str(exc)})
        self._index = index
        return {"items": cards, "loras_dir": str(root), "exists": True, "count": len(cards), "errors": errors, "readonly": True, "note": "只读扫描：不会移动、改名、删除或写入 LoRA 目录"}

    def _build_card(self, p: Path, rel: str, lid: str, size: int, mtime: float) -> dict:
        hdr = read_safetensors_header(p)
        meta = hdr.get("metadata") or {}
        side = read_sidecars(p)
        triggers, trig_src = extract_triggers(meta, side)
        arch = infer_architecture(meta, p.name, hdr.get("tensor_keys"))
        ci = side.get("civitai_info") or {}
        aj = side.get("a1111_json") or {}
        civitai = {}
        if ci:
            civitai = {
                "model_name": ci.get("model", {}).get("name") if isinstance(ci.get("model"), dict) else ci.get("name", ""),
                "version_name": ci.get("name", ""),
                "base_model": ci.get("baseModel", ""),
                "model_id": ci.get("modelId"),
                "version_id": ci.get("id"),
                "url": f"https://civitai.com/models/{ci.get('modelId')}?modelVersionId={ci.get('id')}" if ci.get("modelId") and ci.get("id") else "",
                "trained_words": ci.get("trainedWords") if isinstance(ci.get("trainedWords"), list) else [],
                "description": (ci.get("description") or "")[:300],
            }
            # Civitai 的 baseModel 更准，用来复核/补充架构
            bm = str(civitai.get("base_model") or "")
            if bm and arch["arch"] == "unknown":
                r = infer_architecture({"modelspec.architecture": bm}, p.name)
                if r["arch"] != "unknown":
                    arch = r | {"confidence": "high"}
            elif bm:
                r = infer_architecture({"modelspec.architecture": bm}, p.name)
                if r["arch"] != "unknown" and r["arch"] != arch["arch"]:
                    arch = arch | {"warning": f"头部/文件名推断为 {arch['label']}，Civitai baseModel 写的是 {bm}（{r['label']}）"}
        pref_weight = 0.8
        if isinstance(aj, dict):
            try:
                pw = aj.get("preferred weight", aj.get("preferred_weight"))
                if pw is not None:
                    pref_weight = float(pw)
            except Exception:
                pass
        return {
            "id": lid,
            "rel_path": rel,
            "name": p.stem,
            "filename": p.name,
            "folder": str(Path(rel).parent).replace("\\", "/") if "/" in rel else "",
            "size_bytes": size,
            "size_mb": round(size / 1e6, 1),
            "mtime": mtime,
            "architecture": arch["arch"],
            "architecture_label": arch["label"],
            "architecture_confidence": arch["confidence"],
            "architecture_evidence": arch.get("evidence") or [],
            "architecture_warning": arch.get("warning", ""),
            "triggers": triggers,
            "trigger_source": trig_src,
            "preferred_weight_default": round(pref_weight, 3),
            "header_ok": bool(hdr.get("ok")),
            "header_error": hdr.get("error", ""),
            "tensor_count": hdr.get("tensor_count", 0),
            "metadata_keys": sorted(list(meta.keys()))[:40],
            "sidecars": {
                "civitai_info": bool(side.get("civitai_info")),
                "json": bool(side.get("a1111_json")),
                "sha256_file": side.get("sha256_file", ""),
                "preview": bool(side.get("preview")),
            },
            "preview_url": f"/api/v2/loras/{lid}/preview" if side.get("preview") else "",
            "civitai": civitai,
            "civitai_description": (ci.get("description") or "")[:300] if ci else "",
        }

    def _apply_prefs(self, card: dict) -> dict:
        pr = self.prefs.get(card["id"]) or {}
        return {
            "favorite": bool(pr.get("favorite", False)),
            "category": pr.get("category", ""),
            "recommended_weight": float(pr.get("weight", card.get("preferred_weight_default", 0.8))),
            "notes": pr.get("notes", ""),
            "pref_updated_at": pr.get("updated_at"),
        }

    # ---------- 查/改 ----------
    def _ensure_index(self) -> None:
        if not self._index:
            self.scan()

    def get_card(self, lid: str) -> dict | None:
        self._ensure_index()
        rel = self._index.get(lid)
        if not rel:
            return None
        p = self.abs_of(rel)
        if not p.exists():
            return None
        st = p.stat()
        card = self._build_card(p, rel, lid, st.st_size, st.st_mtime)
        card.update(self._apply_prefs(card))
        return card

    def card_by_rel(self, rel: str) -> dict | None:
        return self.get_card(self.lid_for(rel.replace("\\", "/")))

    def update_prefs(self, lid: str, patch: dict) -> dict | None:
        self._ensure_index()
        if lid not in self._index:
            return None
        cur = dict(self.prefs.get(lid) or {})
        if "favorite" in patch:
            cur["favorite"] = bool(patch["favorite"])
        if "category" in patch:
            cur["category"] = str(patch["category"] or "")[:60]
        if "weight" in patch or "recommended_weight" in patch:
            try:
                w = float(patch.get("weight", patch.get("recommended_weight")))
                cur["weight"] = round(max(0.0, min(2.0, w)), 3)
            except Exception:
                pass
        if "notes" in patch:
            cur["notes"] = str(patch["notes"] or "")[:500]
        cur["updated_at"] = time.time()
        self.prefs[lid] = cur
        self._save_prefs()
        return self.get_card(lid)

    def preview_file(self, lid: str) -> Path | None:
        self._ensure_index()
        rel = self._index.get(lid)
        if not rel:
            return None
        p = self.abs_of(rel)
        pv = find_preview(p)
        if not pv:
            return None
        # 防越界：预览必须仍在 loras 目录内
        root = self.loras_dir.resolve()
        try:
            rp = pv.resolve()
            if rp != root and root not in rp.parents:
                return None
        except Exception:
            return None
        return pv

    # ---------- Multi-LoRA 校验 ----------
    def validate_stack(self, loras: list[dict], engine: str) -> dict:
        """检查 LoRA 叠加与目标引擎是否兼容。不匹配 → ok=False（调用方应拦住）。"""
        allowed = ENGINE_COMPAT.get(engine)
        errors: list[str] = []
        warnings: list[str] = []
        rows: list[dict] = []
        total = 0.0
        for it in loras or []:
            name = str(it.get("name") if isinstance(it, dict) else it)
            try:
                strength = float(it.get("strength", 0.8) if isinstance(it, dict) else 0.8)
            except (TypeError, ValueError):
                # 非数字强度（如 "abc" / None）不报 500，按默认 0.8 并标注
                strength = 0.8
                warnings.append(f"「{name}」的强度不是数字，已按 0.8 估算")
            total += strength
            card = self._find_by_name(name)
            if card is None:
                rows.append({"name": name, "strength": strength, "architecture": "unknown", "architecture_label": ARCH_LABELS["unknown"], "ok": True, "reason": "卡片库未收录该文件（跳过架构检查，按你的 ComfyUI 实际为准）"})
                warnings.append(f"「{name}」不在 LoRA 卡片库中，未能校验架构")
                continue
            arch = card["architecture"]
            if allowed is None:
                ok, reason = True, "该引擎不做架构拦截"
            elif arch == "unknown":
                ok, reason = True, "架构未知：未拦截（请到 Civitai 页面核对底模后再用）"
                warnings.append(f"「{name}」架构未知，未拦截，请自行核对是否兼容 {ENGINE_LABELS.get(engine, engine)}")
            elif arch in allowed:
                ok, reason = True, f"与 {ENGINE_LABELS.get(engine, engine)} 兼容"
            else:
                ok, reason = False, f"「{name}」是 {card['architecture_label']} 的 LoRA，不能套在 {ENGINE_LABELS.get(engine, engine)} 上（会报大量 lora key not loaded 或形状不匹配）"
                errors.append(reason)
            if card.get("architecture_warning"):
                warnings.append(f"「{name}」：{card['architecture_warning']}")
            rows.append({"name": name, "strength": strength, "architecture": arch, "architecture_label": card["architecture_label"], "ok": ok, "reason": reason, "card_id": card["id"], "triggers": card.get("triggers", [])})
        if total > 1.6:
            warnings.append(f"多个 LoRA 强度总和 {total:.2f} > 1.6，容易过拟合/色彩崩坏（社区建议总强度控制在 1.0–1.5）")
        return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "items": rows, "engine": engine, "total_strength": round(total, 3)}

    def _find_by_name(self, name: str) -> dict | None:
        if not name:
            return None
        self._ensure_index()
        want = name.replace("\\", "/").strip()
        # 先按 rel_path 精确匹配，再按文件名/名字模糊匹配
        for lid, rel in self._index.items():
            if rel == want or rel.endswith("/" + want) or Path(rel).name == want:
                return self.get_card(lid)
        stem = Path(want).stem.lower()
        for lid, rel in self._index.items():
            if Path(rel).stem.lower() == stem:
                return self.get_card(lid)
        return None


def validate_stack_for_engine(config, loras: list[dict], engine: str) -> dict:
    """JobManager 使用的便捷入口：只读扫描（不写任何东西）。"""
    if not loras:
        return {"ok": True, "errors": [], "warnings": [], "items": []}
    lib = LoraLibrary(config)
    return lib.validate_stack(loras, engine)
