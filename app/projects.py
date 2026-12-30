"""多项目工作区（Projects，v4.0.0）。

按项目隔离：参考图（仅记录路径）、角色卡引用、提示词模板、通配符变量、成片工程引用、
画廊标签 / 星级 / 备注。**纯元数据索引，绝不移动、不删除、不改名用户原有的
``E:\\成品`` 文件**——老成品原封不动，项目之间只是各自记各自的标签与备注。

存储：``数据目录/projects.json``（原子写）。
"""
from __future__ import annotations

import copy
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = "lowvram-projects/4.0"
MAX_TAGS = 20
MAX_TAG_LEN = 30
MAX_NOTE_LEN = 1000
NAME_LEN = 60


class ProjectError(ValueError):
    pass


def _now() -> float:
    return time.time()


def normalize_tags(tags: Any) -> list[str]:
    """把标签整理成去重、去空白、限长的字符串列表。"""
    if tags is None:
        return []
    if isinstance(tags, str):
        parts = re.split(r"[,，\n]+", tags)
    elif isinstance(tags, (list, tuple)):
        parts = [str(t) for t in tags]
    else:
        return []
    out: list[str] = []
    for raw in parts:
        t = raw.strip().lstrip("#").strip()
        if not t:
            continue
        t = t[:MAX_TAG_LEN]
        if t not in out:
            out.append(t)
        if len(out) >= MAX_TAGS:
            break
    return out


def normalize_rating(value: Any) -> int:
    if value is None or value == "":
        return 0
    try:
        n = int(round(float(value)))
    except Exception:
        raise ProjectError("星级评分必须是 0–5 的整数")
    if n < 0 or n > 5:
        raise ProjectError("星级评分必须是 0–5 的整数")
    return n


def normalize_note(value: Any) -> str:
    if value is None:
        return ""
    return str(value)[:MAX_NOTE_LEN]


def normalize_annotation(patch: dict) -> dict:
    out: dict[str, Any] = {}
    if "tags" in patch:
        out["tags"] = normalize_tags(patch.get("tags"))
    if "rating" in patch:
        out["rating"] = normalize_rating(patch.get("rating"))
    if "note" in patch:
        out["note"] = normalize_note(patch.get("note"))
    return out


class ProjectStore:
    """项目索引 + 当前项目。所有方法只改 projects.json，不碰任何成品文件。"""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "projects.json"
        self.data: dict[str, Any] = {"schema": SCHEMA, "active_id": "", "items": []}
        self.load()

    # ---------- 持久化 ----------
    def load(self) -> dict:
        if self.path.exists():
            try:
                obj = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("items"), list):
                    self.data = {"schema": SCHEMA, "active_id": str(obj.get("active_id") or ""), "items": [self._normalize_item(it) for it in obj["items"] if isinstance(it, dict) and it.get("id")]}
            except Exception:
                pass
        if self.data.get("active_id") and not self.get(self.data["active_id"]):
            self.data["active_id"] = ""
        return self.data

    def save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def _normalize_item(it: dict) -> dict:
        rec = copy.deepcopy(it)
        rec.setdefault("name", "未命名项目")
        rec.setdefault("description", "")
        rec.setdefault("archived", False)
        rec.setdefault("created_at", _now())
        rec.setdefault("updated_at", rec.get("created_at"))
        rec.setdefault("refs", [])
        rec.setdefault("character_ids", [])
        rec.setdefault("prompt_templates", [])
        rec.setdefault("wildcards", {})
        rec.setdefault("storyboard_ids", [])
        rec.setdefault("gallery_annotations", {})
        rec.setdefault("wildcard_mode", "off")
        rec.setdefault("wildcard_vars", {})
        return rec

    # ---------- 查询 ----------
    def list(self, *, include_archived: bool = True) -> list[dict]:
        out = []
        for it in self.data["items"]:
            if not include_archived and it.get("archived"):
                continue
            out.append(self.summary(it))
        return out

    def summary(self, it: dict) -> dict:
        ann = it.get("gallery_annotations") or {}
        tags: list[str] = []
        for a in ann.values():
            for t in a.get("tags") or []:
                if t not in tags:
                    tags.append(t)
        return {
            "id": it["id"],
            "name": it.get("name", ""),
            "description": it.get("description", ""),
            "archived": bool(it.get("archived")),
            "active": it["id"] == self.data.get("active_id"),
            "created_at": it.get("created_at"),
            "updated_at": it.get("updated_at"),
            "counts": {
                "refs": len(it.get("refs") or []),
                "characters": len(it.get("character_ids") or []),
                "prompt_templates": len(it.get("prompt_templates") or []),
                "wildcards": len(it.get("wildcards") or {}),
                "storyboards": len(it.get("storyboard_ids") or []),
                "gallery_items": len(ann),
            },
            "tags": tags,
        }

    def get(self, pid: str) -> dict | None:
        for it in self.data["items"]:
            if it.get("id") == pid:
                return it
        return None

    def active_id(self) -> str:
        pid = str(self.data.get("active_id") or "")
        return pid if pid and self.get(pid) else ""

    def active(self) -> dict | None:
        pid = self.active_id()
        return self.get(pid) if pid else None

    # ---------- 生命周期 ----------
    def create(self, name: str = "", description: str = "") -> dict:
        nm = str(name or "").strip()[:NAME_LEN] or "未命名项目"
        rec = self._normalize_item(
            {
                "id": "p" + uuid.uuid4().hex[:9],
                "name": nm,
                "description": str(description or "").strip()[:500],
                "created_at": _now(),
                "updated_at": _now(),
            }
        )
        self.data["items"].append(rec)
        if not self.data.get("active_id"):
            self.data["active_id"] = rec["id"]
        self.save()
        return rec

    def update(self, pid: str, patch: dict) -> dict:
        rec = self._require(pid)
        if "name" in patch and patch["name"] is not None:
            nm = str(patch["name"]).strip()[:NAME_LEN]
            if nm:
                rec["name"] = nm
        if "description" in patch and patch["description"] is not None:
            rec["description"] = str(patch["description"]).strip()[:500]
        if "wildcard_mode" in patch and patch["wildcard_mode"] is not None:
            m = str(patch["wildcard_mode"]).strip().lower()
            rec["wildcard_mode"] = m if m in ("off", "random", "sequential", "cartesian") else "off"
        if "wildcard_vars" in patch and isinstance(patch["wildcard_vars"], dict):
            rec["wildcard_vars"] = {str(k)[:40]: (v if isinstance(v, list) else str(v)) for k, v in patch["wildcard_vars"].items() if str(k).strip()}
        if "wildcards" in patch and isinstance(patch["wildcards"], dict):
            wc: dict[str, list[str]] = {}
            for k, v in patch["wildcards"].items():
                key = str(k).strip()[:40]
                if not key:
                    continue
                vals = [str(x).strip() for x in (v if isinstance(v, list) else str(v).splitlines()) if str(x).strip()]
                if vals:
                    wc[key] = vals[:500]
            rec["wildcards"] = wc
        rec["updated_at"] = _now()
        self.save()
        return rec

    def activate(self, pid: str) -> dict:
        rec = self._require(pid)
        if rec.get("archived"):
            raise ProjectError("这个项目已归档，请先取消归档再切换")
        self.data["active_id"] = pid
        self.save()
        return {"active_id": pid, "project": rec}

    def set_archived(self, pid: str, archived: bool = True) -> dict:
        rec = self._require(pid)
        rec["archived"] = bool(archived)
        rec["updated_at"] = _now()
        if rec["archived"] and self.data.get("active_id") == pid:
            # 当前项目被归档：自动切到另一个未归档项目（没有就清空当前）
            nxt = next((it for it in self.data["items"] if not it.get("archived")), None)
            self.data["active_id"] = nxt["id"] if nxt else ""
        self.save()
        return {"project": rec, "active_id": self.data.get("active_id", "")}

    def delete(self, pid: str) -> bool:
        """只删除项目元数据记录；绝不删除任何成品/工程/角色卡文件。"""
        before = len(self.data["items"])
        self.data["items"] = [it for it in self.data["items"] if it.get("id") != pid]
        if len(self.data["items"]) == before:
            return False
        if self.data.get("active_id") == pid:
            nxt = next((it for it in self.data["items"] if not it.get("archived")), None)
            self.data["active_id"] = nxt["id"] if nxt else ""
        self.save()
        return True

    def _require(self, pid: str) -> dict:
        rec = self.get(str(pid or ""))
        if not rec:
            raise ProjectError("找不到这个项目")
        return rec

    # ---------- 绑定：参考图 / 角色卡 / 提示词模板 / 成片工程 / 通配符 ----------
    def add_ref(self, pid: str, path: str, note: str = "") -> dict:
        rec = self._require(pid)
        p = str(path or "").strip()
        if not p:
            raise ProjectError("参考图路径不能为空")
        refs = rec.setdefault("refs", [])
        for r in refs:
            if r.get("path") == p:
                r["note"] = str(note or r.get("note", ""))[:200]
                rec["updated_at"] = _now()
                self.save()
                return rec
        refs.append({"path": p, "note": str(note or "")[:200], "added_at": _now(), "exists": Path(p).exists()})
        rec["updated_at"] = _now()
        self.save()
        return rec

    def remove_ref(self, pid: str, path: str) -> dict:
        rec = self._require(pid)
        rec["refs"] = [r for r in (rec.get("refs") or []) if r.get("path") != path]
        rec["updated_at"] = _now()
        self.save()
        return rec

    def bind_storyboard(self, pid: str, storyboard_id: str) -> dict:
        rec = self._require(pid)
        sid = str(storyboard_id or "").strip()
        if not sid:
            raise ProjectError("需要 storyboard_id")
        ids = rec.setdefault("storyboard_ids", [])
        if sid not in ids:
            ids.append(sid)
        rec["updated_at"] = _now()
        self.save()
        return rec

    def unbind_storyboard(self, pid: str, storyboard_id: str) -> dict:
        rec = self._require(pid)
        rec["storyboard_ids"] = [x for x in (rec.get("storyboard_ids") or []) if x != storyboard_id]
        rec["updated_at"] = _now()
        self.save()
        return rec

    def bind_character(self, pid: str, character_id: str) -> dict:
        rec = self._require(pid)
        cid = str(character_id or "").strip()
        if not cid:
            raise ProjectError("需要 character_id")
        ids = rec.setdefault("character_ids", [])
        if cid not in ids:
            ids.append(cid)
        rec["updated_at"] = _now()
        self.save()
        return rec

    def unbind_character(self, pid: str, character_id: str) -> dict:
        rec = self._require(pid)
        rec["character_ids"] = [x for x in (rec.get("character_ids") or []) if x != character_id]
        rec["updated_at"] = _now()
        self.save()
        return rec

    def add_prompt_template(self, pid: str, title: str, text: str) -> dict:
        rec = self._require(pid)
        body = str(text or "").strip()
        if not body:
            raise ProjectError("提示词模板内容不能为空")
        item = {"id": uuid.uuid4().hex[:8], "title": str(title or "").strip()[:60] or body[:24], "text": body[:4000], "created_at": _now()}
        rec.setdefault("prompt_templates", []).append(item)
        rec["updated_at"] = _now()
        self.save()
        return item

    def remove_prompt_template(self, pid: str, template_id: str) -> dict:
        rec = self._require(pid)
        rec["prompt_templates"] = [t for t in (rec.get("prompt_templates") or []) if t.get("id") != template_id]
        rec["updated_at"] = _now()
        self.save()
        return rec

    # ---------- 画廊标注（按项目隔离） ----------
    def gallery_annotations(self, pid: str) -> dict[str, dict]:
        rec = self.get(pid)
        if not rec:
            return {}
        return copy.deepcopy(rec.get("gallery_annotations") or {})

    def set_gallery_meta(self, pid: str, item_id: str, *, tags: Any = None, rating: Any = None, note: Any = None, patch_present: dict | None = None) -> dict:
        rec = self._require(pid)
        iid = str(item_id or "").strip()
        if not iid:
            raise ProjectError("需要 item_id")
        ann = rec.setdefault("gallery_annotations", {})
        cur = dict(ann.get(iid) or {"tags": [], "rating": 0, "note": ""})
        present = patch_present if patch_present is not None else {"tags": tags, "rating": rating, "note": note}
        norm = normalize_annotation(present)
        cur.update(norm)
        cur["updated_at"] = _now()
        ann[iid] = cur
        rec["updated_at"] = _now()
        self.save()
        return cur

    def remove_gallery_meta(self, pid: str, item_id: str) -> bool:
        rec = self.get(pid)
        if not rec:
            return False
        ann = rec.get("gallery_annotations") or {}
        if item_id in ann:
            ann.pop(item_id, None)
            rec["updated_at"] = _now()
            self.save()
            return True
        return False

    # ---------- 导出项目摘要 JSON ----------
    def export_summary(self, pid: str, *, library=None, storyboards=None, gallery=None) -> dict:
        rec = self._require(pid)
        ann = rec.get("gallery_annotations") or {}
        tags: list[str] = []
        for a in ann.values():
            for t in a.get("tags") or []:
                if t not in tags:
                    tags.append(t)
        characters = []
        if library is not None:
            by_id = {c.get("id"): c for c in library.list_characters()}
            characters = [{"id": cid, "name": (by_id.get(cid) or {}).get("name", "（已删除）")} for cid in rec.get("character_ids") or []]
        sbs = []
        if storyboards is not None:
            by_sb = {p.get("id"): p for p in storyboards.list()}
            sbs = [{"id": sid, "title": (by_sb.get(sid) or {}).get("title", "（已删除）"), "exists": sid in by_sb} for sid in rec.get("storyboard_ids") or []]
        gallery_items = []
        for iid, a in ann.items():
            gallery_items.append({"item_id": iid, "tags": a.get("tags") or [], "rating": a.get("rating", 0), "note": a.get("note", "")})
        return {
            "schema": SCHEMA,
            "exported_at": _now(),
            "note": "项目摘要（纯元数据）：不含图片/视频/模型本体，也没有移动或删除任何成品文件。",
            "project": copy.deepcopy(rec),
            "summary": {
                "name": rec.get("name", ""),
                "description": rec.get("description", ""),
                "archived": bool(rec.get("archived")),
                "refs": len(rec.get("refs") or []),
                "characters": characters,
                "prompt_templates": len(rec.get("prompt_templates") or []),
                "wildcards": sorted((rec.get("wildcards") or {}).keys()),
                "storyboards": sbs,
                "gallery_items": gallery_items,
                "tags": tags,
                "ratings": {"count": sum(1 for a in ann.values() if (a.get("rating") or 0) > 0), "avg": round(sum(a.get("rating", 0) for a in ann.values()) / max(1, len(ann)), 2) if ann else 0},
            },
        }
