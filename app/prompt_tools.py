"""提示词工具：质量标签、中文→英文（本地词典优先，联网翻译默认关闭）、提示词库、角色卡。"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import prompt_cards

# ---------------- 中文→英文 本地词典（按短语长度从长到短匹配） ----------------
ZH_EN_GLOSSARY: dict[str, str] = {
    # 人像/人物
    "写实人像": "photorealistic portrait", "女孩": "young woman", "男生": "young man", "女人": "woman", "男人": "man",
    "少女": "young girl", "少年": "young boy", "老人": "elderly person", "小孩": "child", "宝宝": "baby",
    "长发": "long hair", "短发": "short hair", "卷发": "curly hair", "黑发": "black hair", "金发": "blonde hair",
    "银发": "silver hair", "马尾": "ponytail", "刘海": "bangs", "微笑": "smiling", "侧脸": "side profile",
    "半身像": "half-body portrait", "全身": "full body", "特写": "close-up", "正面": "front view",
    "汉服": "hanfu", "和服": "kimono", "西装": "suit", "连衣裙": "dress", "校服": "school uniform",
    "盔甲": "armor", "眼镜": "glasses", "帽子": "hat", "围巾": "scarf", "背包": "backpack",
    # 场景
    "背景": "background", "纯色背景": "solid color background", "白色背景": "white background", "黑色背景": "black background",
    "室内": "indoors", "室外": "outdoors", "森林": "forest", "海边": "seaside", "沙滩": "beach", "城市": "city",
    "街道": "street", "雨夜": "rainy night", "雪景": "snowy landscape", "咖啡馆": "cafe", "图书馆": "library",
    "教室": "classroom", "办公室": "office", "花园": "garden", "山": "mountain", "湖": "lake", "星空": "starry sky",
    "日落": "sunset", "日出": "sunrise", "黄昏": "dusk", "清晨": "early morning", "夜晚": "night",
    "古风建筑": "ancient chinese architecture", "庭院": "courtyard", "桃花": "peach blossoms", "樱花": "cherry blossoms",
    "竹林": "bamboo forest", "亭子": "pavilion", "灯笼": "lanterns", "红墙": "red walls",
    # 光线/氛围
    "柔和光": "soft lighting", "自然光": "natural light", "阳光": "sunlight", "逆光": "backlighting", "侧光": "side lighting",
    "电影感": "cinematic", "戏剧光": "dramatic lighting", "霓虹": "neon lights", "烛光": "candlelight", "月光": "moonlight",
    "朦胧": "hazy", "雾气": "volumetric fog", "清冷": "cool tone", "温暖": "warm tone", "梦幻": "dreamy",
    # 风格/画质
    "二次元": "anime style", "日系": "japanese style", "国风": "chinese traditional art style", "水墨": "ink wash painting",
    "水彩": "watercolor", "油画": "oil painting", "赛博朋克": "cyberpunk", "蒸汽朋克": "steampunk", "像素": "pixel art",
    "插画": "illustration", "概念艺术": "concept art", "3D渲染": "3d render", "动漫": "anime", "电影剧照": "cinematic film still",
    "超高清": "high resolution", "高清": "high definition", "细节丰富": "intricate details", "杰作": "masterpiece",
    "最佳质量": "best quality", "高品质": "high quality", "逼真": "realistic", "照片级": "photorealistic",
    "景深": "shallow depth of field", "广角": "wide angle", "特写镜头": "close-up shot", "中景": "medium shot",
    "全景": "panoramic view", "仰视": "low angle", "俯视": "high angle", "对称构图": "symmetrical composition",
    # 物体
    "产品": "product", "商品": "product", "化妆品": "cosmetics", "香水": "perfume", "手表": "watch", "鞋子": "shoes",
    "耳机": "headphones", "手机": "smartphone", "咖啡": "coffee", "蛋糕": "cake", "花": "flowers", "玫瑰": "roses",
    "猫": "cat", "狗": "dog", "鸟": "bird", "马": "horse", "龙": "dragon", "剑": "sword", "书": "book",
    "棚拍": "studio lighting", "纯色": "solid color", "倒影": "reflection", "水珠": "water droplets",
    # 连接词（保留为英文更自然）
    "桃花树下": "under peach blossom trees", "树下": "under a tree", "穿着": "wearing", "穿": "wearing",
    "一个": "a", "一位": "a", "一只": "a", "在": "in", "的": "", "和": "and", "与": "and", "站在": "standing in",
    "坐在": "sitting on", "拿着": "holding", "看着": "looking at", "穿着": "wearing", "背景是": "with background of",
    "画面": "", "风格": "style", "主题": "theme",
}

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_SORTED_TERMS = sorted(ZH_EN_GLOSSARY.keys(), key=len, reverse=True)


def contains_chinese(text: str) -> bool:
    return bool(_ZH_RE.search(text or ""))


def zh_to_en(text: str, translator: Callable[[str], str] | None = None, online: bool = False) -> dict:
    """中文→英文。默认只用本地词典；online=True 且给了 translator 才联网。

    返回 {"text": 英文结果, "unresolved": [没翻出来的中文片段], "method": "local"|"online"|"none"}
    """
    if not text or not contains_chinese(text):
        return {"text": text or "", "unresolved": [], "method": "none"}
    if online and translator is not None:
        try:
            return {"text": translator(text), "unresolved": [], "method": "online"}
        except Exception:
            pass  # 联网失败回退本地
    out = text
    for zh in _SORTED_TERMS:
        if zh in out:
            en = ZH_EN_GLOSSARY[zh]
            out = out.replace(zh, f" {en} " if en else " ")
    out = re.sub(r"[，、；]+", ", ", out)
    out = re.sub(r"[。]+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    out = re.sub(r"\s*,\s*", ", ", out)
    unresolved = re.findall(r"[\u4e00-\u9fff]+", out)
    return {"text": out, "unresolved": unresolved, "method": "local"}


def append_quality_tags(prompt: str, tags: str) -> str:
    """把模板质量标签补进提示词（已有则不重复）。"""
    base = (prompt or "").strip().rstrip(",")
    if not tags:
        return base
    existing = base.lower()
    add = [t.strip() for t in tags.split(",") if t.strip() and t.strip().lower() not in existing]
    if not add:
        return base
    return (base + ", " + ", ".join(add)) if base else ", ".join(add)


def apply_prompt_pipeline(prompt: str, template: dict, *, auto_translate: bool = True, quality_tags: bool = True,
                          online_translate: bool = False, translator: Callable[[str], str] | None = None) -> dict:
    """中文→英文（可选）→ 补质量标签。返回 {"prompt": 最终正向提示词, "translation": {...}, "tags_added": bool}"""
    text = (prompt or "").strip()
    tr = {"text": text, "unresolved": [], "method": "none"}
    if auto_translate and contains_chinese(text):
        tr = zh_to_en(text, translator=translator, online=online_translate)
        text = tr["text"]
    before = text
    if quality_tags:
        text = append_quality_tags(text, template.get("quality_tags", ""))
    return {"prompt": text, "translation": tr, "tags_added": text != before}


# ---------------- 提示词库 / 角色卡 ----------------
class LibraryStore:
    """提示词库 + 收藏 + 角色卡，存在 data_dir/library.json。

    32 张内置提示词卡片（app/prompt_cards.py）是代码内只读数据，不写进 library.json、
    也不依赖本地已有 JSON：library.json 里只保存「内置卡收藏 id 列表」（card_favorites），
    所以全新空配置目录启动也立刻能列出全部 32 张内置卡，收藏/取消收藏不会丢内置卡，
    也不会动用户手动保存的 prompts。
    """

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "library.json"
        self.data: dict[str, Any] = {"prompts": [], "characters": [], "card_favorites": []}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data["prompts"] = loaded.get("prompts") or []
                    self.data["characters"] = loaded.get("characters") or []
                    favs = loaded.get("card_favorites") or []
                    if isinstance(favs, list):
                        # 只保留仍然存在的内置卡 id，去重保序
                        seen: list[str] = []
                        for cid in favs:
                            if isinstance(cid, str) and cid in prompt_cards.CARDS_BY_ID and cid not in seen:
                                seen.append(cid)
                        self.data["card_favorites"] = seen
            except Exception:
                pass

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 提示词
    def add_prompt(self, text: str, title: str = "", tags: list[str] | None = None, favorite: bool = False, style: str = "") -> dict:
        item = {
            "id": uuid.uuid4().hex[:12],
            "title": title or text[:24],
            "text": text,
            "tags": tags or [],
            "style": style,
            "favorite": bool(favorite),
            "created_at": time.time(),
        }
        self.data["prompts"].append(item)
        self.save()
        return item

    def list_prompts(self, favorite_only: bool = False, query: str = "") -> list[dict]:
        items = self.data["prompts"]
        if favorite_only:
            items = [p for p in items if p.get("favorite")]
        if query:
            q = query.lower()
            items = [p for p in items if q in (p.get("text", "") + " " + p.get("title", "") + " " + " ".join(p.get("tags", []))).lower()]
        return list(items)

    def toggle_favorite(self, prompt_id: str) -> dict | None:
        for p in self.data["prompts"]:
            if p["id"] == prompt_id:
                p["favorite"] = not p.get("favorite")
                self.save()
                return p
        return None

    def delete_prompt(self, prompt_id: str) -> bool:
        before = len(self.data["prompts"])
        self.data["prompts"] = [p for p in self.data["prompts"] if p["id"] != prompt_id]
        if len(self.data["prompts"]) != before:
            self.save()
            return True
        return False

    # 内置 32 张提示词卡片的收藏（只存 id，卡片本体永远从 prompt_cards 读取）
    def card_favorites(self) -> list[str]:
        return list(self.data.get("card_favorites") or [])

    def is_card_favorite(self, card_id: str) -> bool:
        return card_id in self.card_favorites()

    def toggle_card_favorite(self, card_id: str) -> dict:
        cid = str(card_id or "").strip()
        if cid not in prompt_cards.CARDS_BY_ID:
            raise KeyError(f"没有这张内置提示词卡片：{cid or '（空）'}")
        favs = self.card_favorites()
        if cid in favs:
            favs.remove(cid)
            fav = False
        else:
            favs.append(cid)
            fav = True
        self.data["card_favorites"] = favs
        self.save()
        card = prompt_cards.get_card(cid)
        card["favorite"] = fav
        card["builtin"] = True
        return card

    def list_builtin_cards(self, cat: str | None = None, q: str | None = None, favorite_only: bool = False) -> list[dict]:
        """内置 32 张卡片 + 收藏状态（永远来自代码内数据，不读本地 JSON 的卡片列表）。"""
        cards = prompt_cards.list_cards(cat or None, q or None)
        favs = set(self.card_favorites())
        out: list[dict] = []
        for c in cards:
            c["favorite"] = c["id"] in favs
            c["builtin"] = True
            if favorite_only and not c["favorite"]:
                continue
            out.append(c)
        return out

    # 角色卡
    def add_character(self, name: str, appearance: str = "", outfit: str = "", personality: str = "", prompt_en: str = "", negative: str = "") -> dict:
        card = {
            "id": uuid.uuid4().hex[:12],
            "name": name,
            "appearance": appearance,
            "outfit": outfit,
            "personality": personality,
            "prompt_en": prompt_en,
            "negative": negative,
            "created_at": time.time(),
        }
        self.data["characters"].append(card)
        self.save()
        return card

    def list_characters(self) -> list[dict]:
        return list(self.data["characters"])

    def delete_character(self, cid: str) -> bool:
        before = len(self.data["characters"])
        self.data["characters"] = [c for c in self.data["characters"] if c["id"] != cid]
        if len(self.data["characters"]) != before:
            self.save()
            return True
        return False

    def compose_character_prompt(self, cid: str, scene: str = "") -> str:
        for c in self.data["characters"]:
            if c["id"] == cid:
                parts = [c.get("prompt_en") or "", c.get("appearance", ""), c.get("outfit", ""), scene]
                return ", ".join(p.strip(" ,") for p in parts if p and p.strip(" ,"))
        return scene
