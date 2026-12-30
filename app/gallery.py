"""成品归档与画廊：E:\\成品\\YYYY-MM-DD\\image|video\\ + 同名 .json 参数记录。"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

MEDIA_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mov", ".mkv", ".gif"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv"}
MAX_TAGS = 20
MAX_TAG_LEN = 30
MAX_NOTE_LEN = 1000


def safe_name(text: str, max_len: int = 24) -> str:
    s = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", text or "").strip("_")
    return (s[:max_len] or "gen")


class GalleryStore:
    """把生成结果存入输出目录并维护收藏/索引（索引放 data_dir，不污染成品目录）。"""

    def __init__(self, output_dir: str | Path, data_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.data_dir / "gallery_index.json"
        self.index: dict[str, Any] = {"favorites": [], "meta": {}}
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            try:
                obj = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    self.index["favorites"] = obj.get("favorites") or []
                    meta = obj.get("meta")
                    self.index["meta"] = meta if isinstance(meta, dict) else {}
            except Exception:
                pass

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.index, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    # ---------- 标注（标签 / 星级 / 备注，全局默认；项目隔离的标注在 projects.py） ----------
    def get_meta(self, item_id: str) -> dict:
        m = (self.index.get("meta") or {}).get(str(item_id)) or {}
        return {"tags": list(m.get("tags") or []), "rating": int(m.get("rating") or 0), "note": str(m.get("note") or ""), "updated_at": m.get("updated_at")}

    def set_meta(self, item_id: str, *, tags: Any = None, rating: Any = None, note: Any = None, patch_present: dict | None = None) -> dict:
        from .projects import normalize_annotation

        iid = str(item_id or "").strip()
        if not iid:
            raise ValueError("需要 item_id")
        meta = self.index.setdefault("meta", {})
        cur = dict(meta.get(iid) or {"tags": [], "rating": 0, "note": ""})
        present = patch_present if patch_present is not None else {"tags": tags, "rating": rating, "note": note}
        cur.update(normalize_annotation(present))
        cur["updated_at"] = time.time()
        meta[iid] = cur
        self._save()
        return dict(cur)

    def all_tags(self, annotations: dict | None = None) -> list[str]:
        """所有用过的标签（按使用次数降序）。annotations 传入项目标注时以项目为准。"""
        src = annotations if annotations is not None else (self.index.get("meta") or {})
        counts: dict[str, int] = {}
        for m in src.values():
            for t in (m or {}).get("tags") or []:
                counts[t] = counts.get(t, 0) + 1
        return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    # ---------- 保存成品 ----------
    def save_outputs(self, kind: str, files: list[dict], record: dict, when: datetime | None = None) -> dict:
        """files: [{"filename": 原文件名, "data": bytes}] 或 [{"filename", "path": 本地已有文件}]
        record: {prompt, style_id, seed, model, params, changes, duration_s, ...}
        返回 {"dir": ..., "items": [{path, json_path, ...}]}
        """
        when = when or datetime.now()
        base_dir = self.output_dir / when.strftime("%Y-%m-%d") / ("video" if kind == "video" else "image")
        base_dir.mkdir(parents=True, exist_ok=True)
        stamp = when.strftime("%H%M%S")
        style = safe_name(record.get("style_id") or record.get("style") or "gen", 16)
        # seed 会进文件名：强制清洗，防止外部传入的字符串带 / 或 .. 造成路径穿越
        seed = re.sub(r"[^\w\-]", "_", str(record.get("seed", "0") if record.get("seed") is not None else "0"))[:24] or "0"
        items: list[dict] = []
        for i, f in enumerate(files):
            orig = Path(f.get("filename") or f"out_{i}.png")
            ext = orig.suffix.lower() or (".mp4" if kind == "video" else ".png")
            # 防止路径穿越
            ext = re.sub(r"[^.\w]", "", ext)[:8] or ".png"
            name = f"{stamp}_{style}_{seed}" + (f"_{i+1}" if i else "") + ext
            dest = base_dir / name
            n = 1
            while dest.exists():
                n += 1
                dest = base_dir / f"{stamp}_{style}_{seed}_{i+1}_{n}{ext}"
            if "data" in f and f["data"] is not None:
                dest.write_bytes(f["data"])
            elif "path" in f and f["path"]:
                import shutil

                shutil.copy2(f["path"], dest)
            else:
                continue
            meta = dict(record)
            meta.update(
                {
                    "id": uuid.uuid4().hex[:12],
                    "kind": kind,
                    "file": str(dest),
                    "filename": dest.name,
                    "created_at": time.time(),
                    "created_str": when.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            json_path = dest.with_suffix(dest.suffix + ".json")
            json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            items.append({"id": meta["id"], "path": str(dest), "json_path": str(json_path), "filename": dest.name})
        return {"dir": str(base_dir), "items": items}

    # ---------- 画廊 ----------
    def _iter_files(self) -> list[Path]:
        if not self.output_dir.exists():
            return []
        out: list[Path] = []
        for p in self.output_dir.rglob("*"):
            try:
                if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
                    out.append(p)
            except OSError:
                continue
        out.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return out

    def _fav_id(self) -> set:
        return set(self.index.get("favorites") or [])

    def list_items(self, *, kind: str | None = None, style: str | None = None, favorite_only: bool = False, query: str = "", limit: int = 200) -> list[dict]:
        favs = self._fav_id()
        items: list[dict] = []
        q = (query or "").lower()
        for p in self._iter_files():
            if kind and kind in ("image", "video"):
                is_video = p.suffix.lower() in VIDEO_EXTS
                if (kind == "video") != is_video:
                    continue
            meta: dict = {}
            jp = p.with_suffix(p.suffix + ".json")
            if jp.exists():
                try:
                    meta = json.loads(jp.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            item_id = meta.get("id") or str(p)
            if favorite_only and item_id not in favs:
                continue
            if style and meta.get("style_id") != style:
                continue
            if q and q not in json.dumps(meta, ensure_ascii=False).lower() and q not in p.name.lower():
                continue
            item = {
                "id": item_id,
                "path": str(p),
                "filename": p.name,
                "kind": "video" if p.suffix.lower() in VIDEO_EXTS else "image",
                "favorite": item_id in favs,
                "mtime": p.stat().st_mtime,
                "prompt": meta.get("prompt", ""),
                "style_id": meta.get("style_id", ""),
                "seed": meta.get("seed"),
                "model": meta.get("model", ""),
                "params": meta.get("params", {}),
                "changes": meta.get("changes", []),
                "duration_s": meta.get("duration_s"),
                "created_str": meta.get("created_str", ""),
            }
            items.append(item)
            if len(items) >= limit:
                break
        return items

    def search_items(
        self,
        *,
        kind: str | None = None,
        style: str | None = None,
        favorite_only: bool = False,
        query: str = "",
        tag: str = "",
        rating_min: int = 0,
        model: str = "",
        template: str = "",
        date_from: str = "",
        date_to: str = "",
        sort: str = "newest",
        page: int = 1,
        per_page: int = 48,
        annotations: dict | None = None,
    ) -> dict:
        """多维检索 + 分页（数据多了不卡）。

        - annotations：项目隔离标注（None = 用全局 gallery_index.meta）；
        - 过滤条件：kind / style / favorite / q / tag / rating_min / model / template / 日期范围；
        - sort：newest / oldest / rating / name。
        返回 {items, total, page, per_page, pages, all_tags}。
        """
        favs = self._fav_id()
        q = (query or "").strip().lower()
        tag_want = (tag or "").strip().lower()
        model_q = (model or "").strip().lower()
        tpl_q = (template or "").strip().lower()
        try:
            rmin = max(0, min(5, int(rating_min or 0)))
        except Exception:
            rmin = 0
        try:
            pg = max(1, int(page or 1))
            pp = max(1, min(200, int(per_page or 48)))
        except Exception:
            pg, pp = 1, 48
        src_meta = annotations if annotations is not None else (self.index.get("meta") or {})
        ann_empty = annotations is not None
        items: list[dict] = []
        for p in self._iter_files():
            is_video = p.suffix.lower() in VIDEO_EXTS
            if kind in ("image", "video") and (kind == "video") != is_video:
                continue
            meta: dict = {}
            jp = p.with_suffix(p.suffix + ".json")
            if jp.exists():
                try:
                    meta = json.loads(jp.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            item_id = meta.get("id") or str(p)
            if favorite_only and item_id not in favs:
                continue
            if style and meta.get("style_id") != style:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            mtime = st.st_mtime
            created_str = meta.get("created_str") or datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            day = created_str[:10]
            if date_from and day < date_from:
                continue
            if date_to and day > date_to:
                continue
            model_text = " ".join([str(meta.get("model") or ""), json.dumps(meta.get("model_files") or {}, ensure_ascii=False), p.name]).lower()
            if model_q and model_q not in model_text:
                continue
            tpl_text = " ".join([str(meta.get("style_id") or ""), str(meta.get("template_name") or "")]).lower()
            if tpl_q and tpl_q not in tpl_text:
                continue
            ann = (src_meta.get(item_id) or {}) if isinstance(src_meta, dict) else {}
            tags = [str(t) for t in (ann.get("tags") or [])]
            rating = int(ann.get("rating") or 0)
            note = str(ann.get("note") or "")
            if tag_want and not any(t.lower() == tag_want for t in tags):
                continue
            if rmin and rating < rmin:
                continue
            if q:
                hay = json.dumps(meta, ensure_ascii=False).lower() + " " + p.name.lower() + " " + " ".join(tags).lower() + " " + note.lower()
                if q not in hay:
                    continue
            items.append(
                {
                    "id": item_id,
                    "path": str(p),
                    "filename": p.name,
                    "kind": "video" if is_video else "image",
                    "favorite": item_id in favs,
                    "mtime": mtime,
                    "created_str": created_str,
                    "prompt": meta.get("prompt", ""),
                    "original_prompt": meta.get("original_prompt", ""),
                    "style_id": meta.get("style_id", ""),
                    "template_name": meta.get("template_name", ""),
                    "seed": meta.get("seed"),
                    "model": meta.get("model", ""),
                    "engine": meta.get("engine", ""),
                    "params": meta.get("params", {}),
                    "changes": meta.get("changes", []),
                    "duration_s": meta.get("duration_s"),
                    "source_file": meta.get("source_file", ""),
                    "tags": tags,
                    "rating": rating,
                    "note": note,
                    "has_project_annotation": item_id in src_meta if ann_empty else item_id in (self.index.get("meta") or {}),
                }
            )
        if sort == "oldest":
            items.sort(key=lambda x: x["mtime"])
        elif sort == "rating":
            items.sort(key=lambda x: (-x["rating"], -x["mtime"]))
        elif sort == "name":
            items.sort(key=lambda x: x["filename"].lower())
        else:
            items.sort(key=lambda x: -x["mtime"])
        total = len(items)
        pages = max(1, (total + pp - 1) // pp)
        pg = min(pg, pages)
        start = (pg - 1) * pp
        return {
            "items": items[start : start + pp],
            "total": total,
            "page": pg,
            "per_page": pp,
            "pages": pages,
            "all_tags": self.all_tags(src_meta if isinstance(src_meta, dict) else None),
        }

    def toggle_favorite(self, item_id: str) -> bool:
        favs = self._fav_id()
        if item_id in favs:
            favs.discard(item_id)
            state = False
        else:
            favs.add(item_id)
            state = True
        self.index["favorites"] = sorted(favs)
        self._save()
        return state

    def compare(self, id_a: str, id_b: str) -> dict:
        items = {it["id"]: it for it in self.list_items(limit=10000)}
        a, b = items.get(id_a), items.get(id_b)
        if not a or not b:
            raise KeyError("找不到对比的成品（可能已被移走）")
        pa, pb = a.get("params") or {}, b.get("params") or {}
        keys = sorted(set(pa) | set(pb))
        diff = [{"key": k, "a": pa.get(k), "b": pb.get(k)} for k in keys if pa.get(k) != pb.get(k)]
        return {"a": a, "b": b, "diff": diff}

    def path_is_inside_output(self, path: str | Path) -> bool:
        try:
            p = Path(path).resolve()
            root = self.output_dir.resolve()
            return p == root or root in p.parents
        except Exception:
            return False
