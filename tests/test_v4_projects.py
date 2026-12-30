"""v4.0.0 多项目工作区测试（ProjectStore 单元 + API + 画廊隔离 + 导出摘要）。"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.projects import ProjectError, ProjectStore, normalize_annotation, normalize_tags
from app.server import AppContext, create_app


def test_normalize_helpers():
    assert normalize_tags("#风景, 人像,风景\n夜景") == ["风景", "人像", "夜景"]
    assert normalize_annotation({"rating": "4"}) == {"rating": 4}
    with pytest.raises(ProjectError):
        normalize_annotation({"rating": 9})
    with pytest.raises(ProjectError):
        normalize_annotation({"rating": "x"})


def test_project_store_lifecycle(tmp_path):
    store = ProjectStore(tmp_path)
    assert store.list() == [] and store.active() is None
    a = store.create("项目 A", "第一个")
    assert store.active_id() == a["id"], "第一个项目自动成为当前项目"
    b = store.create("项目 B")
    assert store.active_id() == a["id"]
    store.activate(b["id"])
    assert store.active_id() == b["id"]
    # 归档当前项目 → 自动切到另一个未归档项目
    res = store.set_archived(b["id"], True)
    assert res["project"]["archived"] is True and res["active_id"] == a["id"]
    with pytest.raises(ProjectError):
        store.activate(b["id"])
    store.set_archived(b["id"], False)
    store.activate(b["id"])
    # 只删元数据，且删当前项目后自动切到别的
    assert store.delete(b["id"]) is True and store.active_id() == a["id"]
    assert store.delete(b["id"]) is False
    # 重新加载持久化
    store2 = ProjectStore(tmp_path)
    assert [p["name"] for p in store2.list()] == ["项目 A"]
    assert store2.active_id() == a["id"]


def test_project_store_bindings_and_persistence(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("绑定")
    pid = p["id"]
    store.add_ref(pid, "/workspace/E:/成品/a.png", "主角定妆")
    store.add_ref(pid, "/workspace/E:/成品/a.png", "重复添加去重")
    assert len(store.get(pid)["refs"]) == 1 and store.get(pid)["refs"][0]["note"] == "重复添加去重"
    store.remove_ref(pid, "/workspace/E:/成品/a.png")
    assert store.get(pid)["refs"] == []
    store.bind_character(pid, "c1")
    store.bind_character(pid, "c1")
    store.bind_storyboard(pid, "sb1")
    tpl = store.add_prompt_template(pid, "雨夜", "雨夜霓虹 {a|b}")
    with pytest.raises(ProjectError):
        store.add_prompt_template(pid, "空", "   ")
    store.update(pid, {"name": "改名", "wildcard_mode": "cartesian", "wildcards": {"光影": ["晨", "夜"]}, "wildcard_vars": {"天气": ["晴", "雨"]}})
    rec = store.get(pid)
    assert rec["name"] == "改名" and rec["wildcard_mode"] == "cartesian"
    assert rec["character_ids"] == ["c1"] and rec["storyboard_ids"] == ["sb1"]
    assert rec["prompt_templates"][0]["id"] == tpl["id"]
    store.remove_prompt_template(pid, tpl["id"])
    assert store.get(pid)["prompt_templates"] == []
    store.update(pid, {"wildcard_mode": "bogus"})
    assert store.get(pid)["wildcard_mode"] == "off"
    # 持久化
    again = ProjectStore(tmp_path).get(pid)
    assert again["wildcards"] == {"光影": ["晨", "夜"]}


def test_project_store_gallery_annotations_isolated(tmp_path):
    store = ProjectStore(tmp_path)
    a = store.create("A")
    b = store.create("B")
    store.set_gallery_meta(a["id"], "item1", patch_present={"tags": ["风景"], "rating": 5, "note": "A 的备注"})
    store.set_gallery_meta(b["id"], "item1", patch_present={"tags": ["人像"], "rating": 2})
    ann_a = store.gallery_annotations(a["id"])
    ann_b = store.gallery_annotations(b["id"])
    assert ann_a["item1"]["tags"] == ["风景"] and ann_a["item1"]["rating"] == 5
    assert ann_b["item1"]["tags"] == ["人像"] and ann_b["item1"]["rating"] == 2 and ann_b["item1"]["note"] == ""
    # 局部更新不覆盖其他字段
    store.set_gallery_meta(a["id"], "item1", patch_present={"note": "改备注"})
    assert store.gallery_annotations(a["id"])["item1"]["tags"] == ["风景"]
    assert store.remove_gallery_meta(b["id"], "item1") is True
    assert store.gallery_annotations(b["id"]) == {}


def test_projects_api_flow_and_export(cfg, tmp_path):
    # 先放一个真实成品文件，验证删除项目元数据不会动文件
    keep = cfg.output_dir / "2026-12-30" / "image" / "keep.png"
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_bytes(b"PNG")
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        assert c.get("/api/v2/projects").json()["items"] == []
        r = c.post("/api/v2/projects", json={"name": "兰州旅行", "description": "元旦短片"})
        p = r.json()["project"]
        pid = p["id"]
        assert r.json()["active_id"] == pid
        # 更新
        r = c.put(f"/api/v2/projects/{pid}", json={"name": "兰州旅行短片", "wildcard_mode": "random"})
        assert r.json()["project"]["name"] == "兰州旅行短片"
        # 绑定各类元数据
        assert c.post(f"/api/v2/projects/{pid}/refs", json={"path": str(keep), "note": "定妆"}).json()["ok"]
        assert c.post(f"/api/v2/projects/{pid}/refs", json={"path": ""}).status_code == 400
        assert c.post(f"/api/v2/projects/{pid}/characters", json={"character_id": "c1"}).json()["ok"]
        assert c.post(f"/api/v2/projects/{pid}/storyboards", json={"storyboard_id": "sb1"}).json()["ok"]
        assert c.post(f"/api/v2/projects/{pid}/prompt-templates", json={"title": "雨夜", "text": "雨夜霓虹 {a|b}"}).json()["ok"]
        assert c.post(f"/api/v2/projects/{pid}/gallery-meta", json={"item_id": "it1", "tags": ["风景"], "rating": 4, "note": "好"}).json()["meta"]["rating"] == 4
        # 详情
        d = c.get(f"/api/v2/projects/{pid}").json()
        assert d["summary"]["counts"]["refs"] == 1 and d["summary"]["counts"]["gallery_items"] == 1
        assert d["active"] is True
        # 导出摘要 JSON
        e = c.get(f"/api/v2/projects/{pid}/export")
        assert e.status_code == 200 and "project_" in e.headers.get("content-disposition", "")
        ej = e.json()
        assert ej["project"]["id"] == pid and ej["summary"]["name"] == "兰州旅行短片"
        assert ej["summary"]["gallery_items"][0]["tags"] == ["风景"]
        assert "纯元数据" in ej["note"]
        # 新建第二个 → 归档 / 取消归档 / 切换
        p2 = c.post("/api/v2/projects", json={"name": "第二个"}).json()["project"]
        assert c.post(f"/api/v2/projects/{pid}/activate").json()["active_id"] == pid
        a = c.post(f"/api/v2/projects/{pid}/archive", json={"archived": True}).json()
        assert a["project"]["archived"] is True and a["active_id"] == p2["id"]
        assert c.post(f"/api/v2/projects/{pid}/activate").status_code == 400
        assert c.post(f"/api/v2/projects/{pid}/archive", json={"archived": False}).json()["project"]["archived"] is False
        # 删除元数据：成品文件原封不动
        assert c.delete(f"/api/v2/projects/{pid}").status_code == 200
        assert keep.exists() and keep.read_bytes() == b"PNG"
        assert c.get(f"/api/v2/projects/{pid}").status_code == 404
        assert c.get("/api/v2/projects/nope/export").status_code == 404
        assert c.put("/api/v2/projects/nope", json={"name": "x"}).status_code == 404
        assert c.post("/api/v2/projects/nope/refs", json={"path": "x"}).status_code == 404


def test_gallery_api_isolated_by_project(cfg):
    g = ctx_gallery = cfg.output_dir / "2026-12-30" / "image"
    g.mkdir(parents=True, exist_ok=True)
    (g / "a.png").write_bytes(b"PNG1")
    (g / "a.png.json").write_text(json.dumps({"id": "it1", "prompt": "a cat", "style_id": "realistic", "seed": 1, "created_str": "2026-12-30 10:00:00"}), encoding="utf-8")
    (g / "b.png").write_bytes(b"PNG2")
    (g / "b.png.json").write_text(json.dumps({"id": "it2", "prompt": "a dog", "style_id": "anime", "seed": 2, "created_str": "2026-12-30 10:01:00"}), encoding="utf-8")
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        p1 = c.post("/api/v2/projects", json={"name": "项目1"}).json()["project"]
        # 项目1给 it1 打标签
        assert c.post("/api/gallery/it1/meta", json={"tags": ["风景"], "rating": 5, "note": "P1 备注"}).json()["project_id"] == p1["id"]
        p2 = c.post("/api/v2/projects", json={"name": "项目2"}).json()["project"]
        c.post(f"/api/v2/projects/{p2['id']}/activate")
        # 项目2里 it1 没有任何标注（隔离）
        items2 = {x["id"]: x for x in c.get("/api/gallery").json()["items"]}
        assert items2["it1"]["tags"] == [] and items2["it1"]["rating"] == 0 and items2["it1"]["note"] == ""
        # 切回项目1 → 标注还在
        c.post(f"/api/v2/projects/{p1['id']}/activate")
        r1 = c.get("/api/gallery").json()
        items1 = {x["id"]: x for x in r1["items"]}
        assert items1["it1"]["tags"] == ["风景"] and items1["it1"]["rating"] == 5 and items1["it1"]["note"] == "P1 备注"
        assert r1["all_tags"] == ["风景"] and r1["project_id"] == p1["id"]
        # 按标签筛选：项目1剩 1 张，项目2剩 0 张
        assert len(c.get("/api/gallery", params={"tag": "风景"}).json()["items"]) == 1
        c.post(f"/api/v2/projects/{p2['id']}/activate")
        assert len(c.get("/api/gallery", params={"tag": "风景"}).json()["items"]) == 0
        # __global__ 或清空当前项目后使用全局标注
        c.post("/api/gallery/it2/meta", json={"global": True, "tags": ["全局"], "rating": 3})
        g_all = c.get("/api/gallery", params={"project_id": "__global__"}).json()
        gi = {x["id"]: x for x in g_all["items"]}
        assert gi["it2"]["tags"] == ["全局"] and gi["it2"]["rating"] == 3
        # 校验 400
        assert c.post("/api/gallery/it1/meta", json={"rating": 99}).status_code == 400
        assert c.post("/api/gallery/it1/meta", json={}).status_code == 400
