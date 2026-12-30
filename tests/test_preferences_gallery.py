import json
from datetime import datetime
from pathlib import Path

import pytest

from app.gallery import GalleryStore, safe_name
from app.preferences import PreferenceStore


def test_preferences_ab_remember(tmp_path):
    store = PreferenceStore(tmp_path)
    assert store.get_preferred("realistic") is None
    cands = [{"params": {"steps": 4, "cfg": 1.0}}, {"params": {"steps": 6, "cfg": 1.5, "width": 1024, "height": 1024}}]
    r = store.record_ab_choice("realistic", cands, 1)
    assert r["winner_index"] == 1
    pref = store.get_preferred("realistic")
    assert pref["steps"] == 6 and pref["cfg"] == 1.5
    assert len(store.data["ab_history"]) == 1
    # 持久化
    store2 = PreferenceStore(tmp_path)
    assert store2.get_preferred("realistic")["steps"] == 6
    store2.clear_preferred("realistic")
    assert store2.get_preferred("realistic") is None
    with pytest.raises(ValueError):
        store2.record_ab_choice("realistic", cands, 5)


def test_run_stats_only_from_local_history(tmp_path):
    store = PreferenceStore(tmp_path)
    s0 = store.run_stats_summary("image", "realistic")
    assert s0["available"] is False and "暂无" in s0["note"]
    store.record_run("image", "realistic", 4.0, vram_free_mb=5000, vram_used_mb=3000)
    store.record_run("image", "realistic", 6.0, vram_free_mb=4500, vram_used_mb=3500)
    s = store.run_stats_summary("image", "realistic")
    assert s["available"] and s["count"] == 2 and s["median_seconds"] == 5.0
    assert "本机" in s["note"]


def test_gallery_save_and_sidecar(tmp_path):
    out = tmp_path / "成品"
    data = tmp_path / "数据"
    g = GalleryStore(out, data)
    when = datetime(2026, 12, 30, 21, 0, 5)
    res = g.save_outputs("image", [{"filename": "out.png", "data": b"PNG1"}, {"filename": "out2.png", "data": b"PNG2"}], {"prompt": "a cat", "style_id": "realistic", "seed": 42, "params": {"steps": 4}, "changes": ["第 1 次重试：降低了分辨率"]}, when=when)
    items = res["items"]
    assert len(items) == 2
    p = Path(items[0]["path"])
    assert p.exists()
    assert str(p.parent).endswith("2026-12-30/image")
    assert p.name.startswith("210005_realistic_42")
    meta = json.loads(Path(items[0]["json_path"]).read_text(encoding="utf-8"))
    assert meta["seed"] == 42 and meta["changes"] and meta["kind"] == "image"
    assert p.with_suffix(".png.json").exists()
    # 同秒再存不覆盖
    res2 = g.save_outputs("image", [{"filename": "out.png", "data": b"PNG3"}], {"style_id": "realistic", "seed": 42}, when=when)
    assert Path(res2["items"][0]["path"]) != p


def test_gallery_video_and_list_filters(tmp_path):
    g = GalleryStore(tmp_path / "成品", tmp_path / "数据")
    vid = tmp_path / "raw.mp4"
    vid.write_bytes(b"VIDEO")
    g.save_outputs("video", [{"filename": "v.mp4", "path": str(vid)}], {"style_id": "video_default", "seed": 1, "prompt": "neon train"})
    g.save_outputs("image", [{"filename": "a.png", "data": b"IMG"}], {"style_id": "anime", "seed": 2, "prompt": "1girl anime"})
    all_items = g.list_items()
    assert len(all_items) == 2
    assert len(g.list_items(kind="video")) == 1
    assert g.list_items(kind="video")[0]["prompt"] == "neon train"
    assert len(g.list_items(style="anime")) == 1
    assert len(g.list_items(query="neon")) == 1
    # 收藏
    first = all_items[0]
    assert g.toggle_favorite(first["id"]) is True
    assert len(g.list_items(favorite_only=True)) == 1
    assert g.toggle_favorite(first["id"]) is False
    # 对比
    img_item = [i for i in g.list_items() if i["kind"] == "image"][0]
    vid_item = [i for i in g.list_items() if i["kind"] == "video"][0]
    # 让两张图片可对比
    g.save_outputs("image", [{"filename": "b.png", "data": b"IMG2"}], {"style_id": "anime", "seed": 3, "params": {"steps": 28, "cfg": 5.5}})
    imgs = [i for i in g.list_items(kind="image")]
    c = g.compare(imgs[0]["id"], imgs[1]["id"])
    assert "diff" in c


def test_gallery_path_traversal_blocked(tmp_path):
    g = GalleryStore(tmp_path / "成品", tmp_path / "数据")
    assert g.path_is_inside_output(tmp_path / "成品" / "2026-12-30" / "x.png") is True
    assert g.path_is_inside_output(tmp_path / "秘密.txt") is False
    assert g.path_is_inside_output("/etc/passwd") is False


def test_safe_name():
    assert safe_name("../../etc/passwd") == "etc_passwd"
    assert safe_name("") == "gen"
