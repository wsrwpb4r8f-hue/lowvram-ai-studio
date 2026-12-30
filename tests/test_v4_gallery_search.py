"""v4.0.0 画廊升级测试：标签/星级/备注、多维组合筛选、分页、API。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.gallery import GalleryStore
from app.server import AppContext, create_app


def _make_item(output_dir: Path, day: str, name: str, *, kind: str = "image", meta: dict | None = None, mtime: float | None = None) -> dict:
    folder = output_dir / day / kind
    folder.mkdir(parents=True, exist_ok=True)
    ext = ".mp4" if kind == "video" else ".png"
    p = folder / f"{name}{ext}"
    p.write_bytes(b"DATA")
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    rec = {
        "id": f"{day}-{name}",
        "prompt": f"prompt for {name}",
        "style_id": "realistic",
        "seed": 1,
        "created_str": f"{day} 12:00:00",
        "model": "flux-2-klein-4b",
        "params": {"steps": 8, "cfg": 1.0},
    }
    rec.update(meta or {})
    (folder / f"{name}{ext}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


@pytest.fixture
def gstore(cfg, tmp_path):
    out = tmp_path / "成品"
    st = GalleryStore(out, cfg.data_dir)
    for i in range(25):
        day = f"2026-12-{(i % 20) + 1:02d}"
        _make_item(out, day, f"img{i:02d}", meta={"style_id": "anime" if i % 2 else "realistic", "model": "sdxl" if i % 3 == 0 else "flux-2-klein-4b", "template_name": "夜街" if i % 5 == 0 else "", "prompt": f"a cat number {i}" if i % 4 else "a dog swimming"}, mtime=1_700_000_000 + i * 10)
    _make_item(out, "2026-12-25", "clip1", kind="video", meta={"style_id": "cinematic", "model": "wan-2.2", "prompt": "ocean waves video", "duration_s": 5.0}, mtime=1_700_000_000 + 300)
    return st, out


def test_detail_pagination(gstore):
    st, out = gstore
    r = st.search_items(per_page=10, page=1)
    assert r["total"] == 26 and r["pages"] == 3 and len(r["items"]) == 10
    r2 = st.search_items(per_page=10, page=3)
    assert len(r2["items"]) == 6
    r3 = st.search_items(per_page=10, page=99)
    assert r3["page"] == 3, "页码超界自动收敛到最后一页"
    # per_page 上限夹到 200
    assert st.search_items(per_page=9999)["per_page"] == 200
    # 非法分页参数不崩
    assert st.search_items(page="x", per_page="y")["page"] == 1


def test_kind_and_query_filters(gstore):
    st, _ = gstore
    assert st.search_items(kind="video")["total"] == 1
    assert st.search_items(kind="image")["total"] == 25
    assert st.search_items(query="dog swimming")["total"] == 7
    assert st.search_items(query="OCEAN")["total"] == 1  # 大小写不敏感
    assert st.search_items(query="img03")["total"] == 1  # 搜文件名


def test_model_template_date_style_filters(gstore):
    st, _ = gstore
    assert st.search_items(model="sdxl")["total"] == 9
    assert st.search_items(model="FLUX-2")["total"] == 16
    assert st.search_items(template="夜街")["total"] == 5
    assert st.search_items(style="anime")["total"] == 12
    r = st.search_items(date_from="2026-12-05", date_to="2026-12-10")
    assert r["total"] == 7
    assert st.search_items(date_from="2026-12-25")["total"] == 1


def test_meta_tags_rating_note_filters_and_sort(gstore):
    st, _ = gstore
    items = st.search_items(per_page=50)["items"]
    ids = [x["id"] for x in items]
    st.set_meta(ids[0], tags=["风景", "精选"], rating=5, note="最好看的一张")
    st.set_meta(ids[1], tags=["人像"], rating=3)
    st.set_meta(ids[2], tags="风景,夜景", rating=1)
    assert st.search_items(tag="风景")["total"] == 2
    assert st.search_items(tag="精选")["total"] == 1
    assert st.search_items(rating_min=3)["total"] == 2
    assert st.search_items(rating_min=5)["total"] == 1
    assert st.search_items(query="最好看")["total"] == 1
    assert st.search_items(query="夜景")["total"] == 1
    assert st.search_items(sort="rating")["items"][0]["id"] == ids[0]
    srt = st.search_items(sort="oldest")["items"]
    assert srt[0]["created_str"] < srt[-1]["created_str"]
    assert st.all_tags() == ["风景", "人像", "夜景", "精选"]


def test_favorite_filter_and_validation(gstore):
    st, _ = gstore
    items = st.search_items(per_page=50)["items"]
    st.toggle_favorite(items[0]["id"])
    assert st.search_items(favorite_only=True)["total"] == 1
    st.set_meta(items[0]["id"], tags=["风景", "精选"], rating=5)
    with pytest.raises(ValueError):
        st.set_meta(items[0]["id"], rating=7)
    with pytest.raises(ValueError):
        st.set_meta("", tags=["a"])
    # 持久化
    st2 = GalleryStore(st.output_dir, st.data_dir)
    assert st2.get_meta(items[0]["id"])["tags"] == ["风景", "精选"]
    assert st2.get_meta(items[0]["id"])["rating"] == 5


def test_project_annotations_override_global(gstore):
    st, _ = gstore
    items = st.search_items(per_page=50)["items"]
    iid = items[0]["id"]
    st.set_meta(iid, tags=["全局"], rating=2)
    proj_ann = {iid: {"tags": ["项目"], "rating": 5, "note": "项目备注"}}
    r = st.search_items(annotations=proj_ann)
    it = next(x for x in r["items"] if x["id"] == iid)
    assert it["tags"] == ["项目"] and it["rating"] == 5 and it["note"] == "项目备注"
    assert r["all_tags"] == ["项目"]
    # 项目里没有标注的条目 → tags 为空（隔离，不泄露全局标注）
    other = next(x for x in r["items"] if x["id"] != iid)
    assert other["tags"] == [] and other["rating"] == 0
    assert st.search_items(annotations=proj_ann, tag="全局")["total"] == 0


def test_gallery_api_pagination_and_meta(cfg, tmp_path):
    out = Path(cfg.output_dir)
    for i in range(5):
        _make_item(out, "2026-12-20", f"x{i}", meta={"prompt": f"cat {i}"})
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        r = c.get("/api/gallery", params={"per_page": 2, "page": 1}).json()
        assert r["total"] == 5 and r["pages"] == 3 and len(r["items"]) == 2
        assert "all_tags" in r and r["project_id"] == ""
        iid = r["items"][0]["id"]
        m = c.post(f"/api/gallery/{iid}/meta", json={"tags": ["猫"], "rating": 4, "note": "不错"}).json()
        assert m["meta"]["tags"] == ["猫"] and m["project_id"] == ""
        assert c.get("/api/gallery", params={"tag": "猫"}).json()["total"] == 1
        assert c.get("/api/gallery", params={"rating_min": "4"}).json()["total"] == 1
        # 空项目/好评保留：更新备注不清掉标签
        c.post(f"/api/gallery/{iid}/meta", json={"note": "新备注"})
        got = c.get("/api/gallery", params={"q": "新备注"}).json()["items"][0]
        assert got["tags"] == ["猫"] and got["rating"] == 4
        # 旧参数仍兼容
        assert c.get("/api/gallery", params={"kind": "image", "q": "cat"}).json()["total"] == 5


def test_save_outputs_meta_and_file_integrity(cfg):
    st = GalleryStore(cfg.output_dir, cfg.data_dir)
    res = st.save_outputs("image", [{"filename": "a.png", "data": b"IMG"}], {"style_id": "anime", "seed": 12, "prompt": "p"})
    assert len(res["items"]) == 1
    item = res["items"][0]
    assert Path(item["path"]).exists()
    st.set_meta(item["id"], tags=["新"], rating=5)
    assert st.search_items(tag="新")["items"][0]["id"] == item["id"]
