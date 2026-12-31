"""v4.2.0 一键模板测试：首帧抄运镜 + 漫剧分镜。

覆盖：preset schema、强度修饰、首帧图安全校验（拒绝路径穿越）、FastH3-Omni payload 契约
（image_refs + video_prompt_type="I" + profile=4）、漫剧分镜一致性锁与运镜配对、
FastAPI 路由（回环 200 / 非回环 LAN 401）、以及 storyboard 对 fasth3_omni 的 Ref2VA 识别。
"""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import __version__, oneclick_templates as oc, storyboard
from app.config import VERSION
from app.jobs import Job
from app.server import AppContext, create_app
from app.wangp_client import build_settings, is_ref2va_model

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")

EXPECTED_CAMERA_NAMES = {
    "缓慢推近",
    "电影拉远",
    "左右摇移",
    "360° 环绕",
    "俯拍升起",
    "一镜到底跟拍",
    "希区柯克变焦",
    "微手持呼吸感",
}
EXPECTED_COMIC_NAMES = {"都市反转", "国风仙侠", "校园甜宠", "悬疑惊悚"}
REQUIRED_CAMERA_KEYS = {
    "id",
    "name",
    "description",
    "motion_prompt_en",
    "motion_prompt_zh",
    "recommended_duration_s",
    "recommended_steps",
    "recommended_resolution",
    "default_intensity",
    "intensity_modifiers",
}


def real_png(size=(32, 32), color=(120, 170, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


# ============================================================
# 1) 版本与运镜 preset schema
# ============================================================
def test_version_is_4_3_2():
    assert __version__ == "4.3.2" and VERSION == "4.3.2"
    assert "v4.3.2" in HTML


def test_camera_presets_schema_and_ids():
    presets = oc.list_camera_presets()
    assert len(presets) == 8
    assert len({p["id"] for p in presets}) == 8
    assert {p["name"] for p in presets} == EXPECTED_CAMERA_NAMES
    for p in presets:
        assert REQUIRED_CAMERA_KEYS <= set(p), p.get("id")
        assert isinstance(p["id"], str) and p["id"].strip()
        assert isinstance(p["description"], str) and p["description"].strip()
        assert isinstance(p["motion_prompt_en"], str) and len(p["motion_prompt_en"]) > 20
        assert isinstance(p["motion_prompt_zh"], str) and p["motion_prompt_zh"].strip()
        assert p["recommended_steps"] == 8
        assert p["recommended_resolution"] == "832x480"
        assert p["default_intensity"] in oc.INTENSITY_CHOICES
        assert 0 < float(p["recommended_duration_s"]) <= 15
        mods = p["intensity_modifiers"]
        assert set(mods.keys()) == set(oc.INTENSITY_CHOICES)
        for lvl in oc.INTENSITY_CHOICES:
            assert mods[lvl]["zh"].strip() and mods[lvl]["en"].strip()
        assert p["model_type"] == oc.FASTH3_OMNI_MODEL
    # 深拷贝：改返回值不影响常量
    cp = oc.list_camera_presets()
    cp[0]["name"] = "被改了"
    assert oc.list_camera_presets()[0]["name"] != "被改了"


def test_intensity_normalization_and_prompt_modifiers():
    preset = oc.get_camera_preset("dolly_zoom_vertigo")
    assert oc.normalize_intensity(None, default=preset["default_intensity"]) == "strong"
    assert oc.normalize_intensity("SUBTLE") == "subtle"
    with pytest.raises(oc.OneClickError):
        oc.normalize_intensity("crazy")
    with pytest.raises(oc.OneClickError):
        oc.get_camera_preset("nope")

    p_subtle = oc.build_camera_motion_prompt(preset, intensity="subtle", subject="rainy neon street", scene="night alley")
    p_strong = oc.build_camera_motion_prompt(preset, intensity="strong", subject="rainy neon street", scene="night alley")
    assert p_subtle != p_strong
    assert preset["intensity_modifiers"]["subtle"]["en"] in p_subtle
    assert preset["intensity_modifiers"]["strong"]["en"] in p_strong
    for text in (p_subtle, p_strong):
        assert storyboard.validate_ref2va_sections(text)
        assert preset["motion_prompt_en"] in text
        assert "rainy neon street" in text and "night alley" in text
    assert oc.camera_motion_line_zh(preset, "strong").endswith("）")
    assert oc.camera_motion_line(preset, "subtle").startswith(preset["motion_prompt_en"])
    assert oc.frames_for_duration(4.0) == 81 and oc.frames_for_duration(5.0) == 124 and oc.frames_for_duration(10.0) == 241


# ============================================================
# 2) 首帧图路径安全校验
# ============================================================
def test_first_frame_path_validation_rejects_traversal(tmp_path):
    root = tmp_path / "成品"
    root.mkdir()
    img = root / "first.png"
    img.write_bytes(real_png())
    assert oc.validate_first_frame_path(str(img), [root]) == img.resolve()
    assert oc.validate_first_frame_path(str(img), [str(root)]) == img.resolve()

    outside = tmp_path / "secret.png"
    outside.write_bytes(real_png())
    # 越界绝对路径
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path(str(outside), [root])
    # .. 穿越（POSIX / Windows 两种写法）
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path(str(root / ".." / "secret.png"), [root])
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path("..\\..\\secret.png", [root])
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path(str(root) + "/../../etc/passwd", [root])
    # 符号链接逃逸：目录内链接指向目录外
    link = root / "link.png"
    try:
        link.symlink_to(outside)
    except OSError:
        link = None
    if link is not None:
        with pytest.raises(oc.PathBlockedError):
            oc.validate_first_frame_path(str(link), [root])
    # 空 / null 字节 / 没有白名单
    with pytest.raises(oc.OneClickError):
        oc.validate_first_frame_path("", [root])
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path(str(root / "a\x00.png"), [root])
    with pytest.raises(oc.PathBlockedError):
        oc.validate_first_frame_path(str(img), [])
    # 目录内但不存在
    with pytest.raises(oc.OneClickError):
        oc.validate_first_frame_path(str(root / "missing.png"), [root])


def test_build_payload_rejects_outside_image_path(tmp_path):
    outside = tmp_path / "secret.png"
    outside.write_bytes(real_png())
    with pytest.raises(oc.PathBlockedError):
        oc.build_camera_move_payload("slow_dolly_in", image_path=str(outside), allowed_roots=[tmp_path / "成品"])


# ============================================================
# 3) FastH3-Omni payload 契约
# ============================================================
def test_camera_move_payload_fasth3_omni_contract(tmp_path):
    root = tmp_path / "成品"
    root.mkdir()
    img = root / "first frame.png"
    img.write_bytes(real_png())

    payload = oc.build_camera_move_payload(
        "slow_dolly_in",
        image_path=str(img),
        allowed_roots=[root],
        intensity="strong",
        subject="young woman in a black trench coat",
        scene="rainy neon street at night",
        duration_s=5,
        seed=7,
    )
    assert payload["model_type"] == "minimax_h3_fasth3_omni"
    assert is_ref2va_model(payload["model_type"]) is True
    assert payload["mode"] == "i2v"
    assert payload["video_prompt_type"] == "I"
    assert payload["profile"] == "4"
    assert payload["steps"] == 8
    assert payload["resolution"] == "832x480"
    assert payload["frames"] == 124 and payload["fps"] == 24
    assert payload["seed"] == 7
    assert payload["image_b64"].startswith("data:image/png;base64,")
    assert payload["template_name"] == "运镜·缓慢推近"
    assert payload["oneclick"]["preset_id"] == "slow_dolly_in"
    assert payload["oneclick"]["intensity"] == "strong"
    assert payload["oneclick"]["ref2va"] is True
    assert "V2V" in payload["oneclick"]["honest_note"]

    sp = payload["settings_preview"]
    assert sp["model_type"] == "minimax_h3_fasth3_omni"
    assert sp["video_prompt_type"] == "I"
    assert sp["image_refs"] == [str(img.resolve())]
    assert sp["image_prompt_type"] == "S"
    assert sp["image_start"] == str(img.resolve())
    assert sp["resolution"] == "832x480" and sp["video_length"] == 124 and sp["num_inference_steps"] == 8
    assert sp["seed"] == 7

    prompt = payload["prompt"]
    assert storyboard.validate_ref2va_sections(prompt)
    assert "slow dolly-in" in prompt
    assert "young woman in a black trench coat" in prompt

    # 用现有 build_settings 复核：同样的字段确实产出 image_refs + video_prompt_type="I"
    settings = build_settings(
        prompt,
        model_type=payload["model_type"],
        resolution=payload["resolution"],
        frames=payload["frames"],
        steps=payload["steps"],
        fps=payload["fps"],
        image_path=str(img),
        seed=payload["seed"],
        video_prompt_type=payload["video_prompt_type"],
    )
    assert settings["image_refs"] == [str(img.resolve())]
    assert settings["video_prompt_type"] == "I"
    assert is_ref2va_model(settings["model_type"])


def test_camera_move_payload_from_upload_defaults_and_errors():
    png = real_png()
    payload = oc.build_camera_move_payload("orbit_arc", image_b64=data_url(png))
    assert payload["profile"] == "4" and payload["video_prompt_type"] == "I"
    assert payload["resolution"] == "832x480" and payload["steps"] == 8 and payload["frames"] == 124
    assert payload["oneclick"]["intensity"] == "medium"  # orbit_arc 默认
    assert payload["oneclick"]["source"] == "upload"
    sp = payload["settings_preview"]
    assert len(sp["image_refs"]) == 1 and sp["video_prompt_type"] == "I"
    assert sp["image_refs"][0].endswith(">")  # 上传图的占位路径（运行时是 temp/inputs/i2v_<job>.png）

    # 没有首帧图 / 坏 base64 / 不是图片 / 未知 preset / 非法参数
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc")
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc", image_b64="data:image/png;base64,!!!not-base64!!!")
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc", image_b64="data:image/png;base64," + base64.b64encode(b"plain text not image").decode())
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("nope", image_b64=data_url(png))
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc", image_b64=data_url(png), intensity="warp")
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc", image_b64=data_url(png), resolution="9999x1")
    with pytest.raises(oc.OneClickError):
        oc.build_camera_move_payload("orbit_arc", image_b64=data_url(png), seed="abc")

    # 自定义 duration 4s → 81 帧；profile 可改但仍限合法值；
    # v4.3.0：FastH3-Omni pruned 固定 8 步蒸馏（真机 16 步实测无效）→ steps 传 12 也写死 8
    p2 = oc.build_camera_move_payload("orbit_arc", image_b64=data_url(png), duration_s=4, profile="4.5", steps=12)
    assert p2["frames"] == 81 and p2["profile"] == "4.5" and p2["steps"] == 8
    assert p2["steps_locked"] is True and p2["steps_requested_ignored"] == 12
    assert p2["settings_preview"]["num_inference_steps"] == 8
    assert "固定 8 步蒸馏" in p2["steps_note"]


# ============================================================
# 4) 漫剧分镜 preset schema 与展开
# ============================================================
def test_comic_presets_schema():
    presets = oc.list_comic_presets()
    assert len(presets) == 4
    assert {p["name"] for p in presets} == EXPECTED_COMIC_NAMES
    cam_ids = {p["id"] for p in oc.list_camera_presets()}
    for p in presets:
        assert p["aspect"] == "9:16"
        assert 3 <= int(p["min_shots"]) <= int(p["shot_count"]) <= int(p["max_shots"]) <= 4
        assert p["style_lock_prefix"].strip() and p["character_lock_prefix"].strip()
        assert p["style_id"] in {"cinematic", "guofeng", "anime", "realistic", "ecommerce"}
        assert len(p["beats"]) == 4
        assert p["bgm_mood"]["name_zh"].strip() and p["bgm_mood"]["prompt_en"].strip()
        assert p["subtitle_style"]["name_zh"].strip() and p["subtitle_style"]["description_zh"].strip()
        dialogues = [b.get("dialogue", "") for b in p["beats"]]
        assert any(d.strip() for d in dialogues)  # 台词节拍
        for b in p["beats"]:
            assert b["camera_preset"] in cam_ids
            assert b["shot_type"] in storyboard.SHOT_TYPES
            assert b["action_zh"].strip()
            assert b["intensity"] in oc.INTENSITY_CHOICES
    with pytest.raises(oc.OneClickError):
        oc.get_comic_preset("nope")


@pytest.mark.parametrize("shot_count", [3, 4])
def test_comic_expansion_locks_style_character_and_camera_pairing(shot_count):
    cam_ids = {p["id"] for p in oc.list_camera_presets()}
    premise = "雨夜被当众羞辱的外卖员，其实是隐姓埋名的集团继承人"
    character = "25 岁短黑发男生，黑色卫衣，胸前挂着工牌"
    for preset in oc.list_comic_presets():
        proj = oc.expand_comic_preset(
            preset["id"], premise=premise, character=character, shot_count=shot_count, base_seed=12345
        )
        assert proj["aspect"] == "9:16"
        assert len(proj["scenes"]) == shot_count
        assert proj["style_prompt"] == preset["style_lock_prefix"]
        assert preset["character_lock_prefix"] in proj["character"]["prompt_en"]
        assert preset["character_lock_prefix"] in proj["character"]["subject_definition"]
        assert character in proj["character"]["prompt_en"] and character in proj["character"]["appearance"]
        assert proj["video"]["model_type"] == "minimax_h3_fasth3_omni"
        assert proj["video"]["profile"] == "4" and proj["video"]["steps"] == 8
        assert proj["video"]["resolution"] == "832x480"
        assert proj["comic"]["preset_id"] == preset["id"]
        assert proj["comic"]["shot_count"] == shot_count
        assert proj["comic"]["preset_name"] == preset["name"]
        assert proj["comic"]["bgm_mood"]["name_zh"] == preset["bgm_mood"]["name_zh"]
        assert proj["comic"]["subtitle_style"]["id"] == preset["subtitle_style"]["id"]
        assert [s["camera_preset"] for s in proj["scenes"]] == proj["comic"]["camera_sequence"]

        for sc in proj["scenes"]:
            assert sc["camera_preset"] in cam_ids
            cam = oc.get_camera_preset(sc["camera_preset"])
            assert sc["camera"] == cam["name"]
            assert sc["style_lock"] == preset["style_lock_prefix"]
            assert sc["character_lock"] == preset["character_lock_prefix"]
            assert premise in sc["prompt"]
            assert sc["camera_motion_en"].startswith(cam["motion_prompt_en"])
            assert sc["frames"] in storyboard.DURATION_CHOICES_FRAMES
            assert sc["seed"] >= 12345

            img_prompt = storyboard.compose_image_prompt(sc, proj)
            assert preset["style_lock_prefix"] in img_prompt
            assert preset["character_lock_prefix"] in img_prompt
            assert premise in img_prompt

            vp = storyboard.build_video_prompt(sc, proj, "minimax_h3_fasth3_omni")
            assert storyboard.validate_ref2va_sections(vp)
            assert cam["motion_prompt_en"] in vp
            assert preset["character_lock_prefix"] in vp
            if sc["subtitle"]:
                assert sc["subtitle"] in vp

        if shot_count == 3:
            # 3 镜保留「开场 → 反转/高潮 → 收尾」：与模板 beat[0] / beat[2] / beat[3] 对应
            seq = [b["camera_preset"] for b in preset["beats"]]
            assert proj["comic"]["camera_sequence"] == [seq[0], seq[2], seq[3]]


def test_comic_expansion_without_premise_uses_defaults_and_saves(cfg):
    proj = oc.expand_comic_preset("guofeng_xianxia")
    assert proj["title"] == "国风仙侠"
    assert len(proj["scenes"]) == 4
    preset = oc.get_comic_preset("guofeng_xianxia")
    assert proj["character"]["appearance"] == preset["default_character"]
    store = storyboard.StoryboardStore(cfg.data_dir)
    store.save(proj)
    loaded = store.load(proj["id"])
    assert loaded and loaded["id"] == proj["id"] and len(loaded["scenes"]) == 4
    assert loaded["comic"]["preset_id"] == "guofeng_xianxia"
    assert any(item["id"] == proj["id"] for item in store.list())
    with pytest.raises(oc.OneClickError):
        oc.expand_comic_preset("urban_reversal", shot_count="abc")
    with pytest.raises(oc.OneClickError):
        oc.expand_comic_preset("urban_reversal", intensity="bad")


# ============================================================
# 5) FastAPI 路由：回环 200 + 非回环 LAN 401
# ============================================================
def test_oneclick_api_loopback_and_launch(cfg, tmp_path):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    captured = {}
    calls = []

    def fake_submit_video(req):
        captured["req"] = req
        return Job(id="ocjob00001", kind="video", stage="排队中")

    async def fake_run(pid, scene_ids=None):
        calls.append(pid)
        return {"ok": True, "status": "done"}

    ctx.jobs.submit_video = fake_submit_video
    ctx.storyboard_runner.run = fake_run

    with TestClient(app) as c:
        r = c.get("/api/v2/oneclick/camera-presets")
        assert r.status_code == 200
        body = r.json()
        assert len(body["items"]) == 8
        assert body["defaults"]["model_type"] == "minimax_h3_fasth3_omni"
        assert body["defaults"]["profile"] == "4"
        assert body["defaults"]["steps"] == 8 and body["defaults"]["resolution"] == "832x480"
        assert "honest_note" in body

        r = c.get("/api/v2/oneclick/comic-presets")
        assert r.status_code == 200 and len(r.json()["items"]) == 4
        assert r.json()["aspect"] == "9:16"

        png = real_png()
        r = c.post("/api/v2/oneclick/camera-move/build", json={"preset_id": "slow_dolly_in", "image_b64": data_url(png), "subject": "雨夜街头"})
        assert r.status_code == 200, r.text
        pub = r.json()["payload"]
        assert pub["model_type"] == "minimax_h3_fasth3_omni"
        assert pub["profile"] == "4" and pub["video_prompt_type"] == "I"
        assert pub["settings_preview"]["image_refs"] and pub["settings_preview"]["video_prompt_type"] == "I"
        assert "image_b64" not in pub and pub["image_b64_bytes"] > 0

        # 未知 preset → 400
        assert c.post("/api/v2/oneclick/camera-move/build", json={"preset_id": "nope", "image_b64": data_url(png)}).status_code == 400
        # 越界路径 → 403（路径穿越防护）
        outside = tmp_path / "outside.png"
        outside.write_bytes(png)
        assert c.post("/api/v2/oneclick/camera-move/build", json={"preset_id": "slow_dolly_in", "image_path": str(outside)}).status_code == 403
        assert c.post("/api/v2/oneclick/camera-move/build", json={"preset_id": "slow_dolly_in", "image_path": str(cfg.output_dir) + "/../../etc/passwd"}).status_code == 403

        # launch：走现有 jobs.submit_video，payload 契约正确
        r = c.post("/api/v2/oneclick/camera-move/launch", json={"preset_id": "orbit_arc", "image_b64": data_url(png), "seed": 9})
        assert r.status_code == 200, r.text
        assert r.json()["job"]["id"] == "ocjob00001"
        req = captured["req"]
        assert req["model_type"] == "minimax_h3_fasth3_omni" and req["profile"] == "4"
        assert req["video_prompt_type"] == "I" and req["mode"] == "i2v"
        assert req["image_b64"].startswith("data:image/png;base64,")
        assert req["settings_preview"]["image_refs"] and req["settings_preview"]["video_prompt_type"] == "I"
        assert req["seed"] == 9

        # 漫剧分镜 build：保存进现有 storyboard store
        r = c.post(
            "/api/v2/oneclick/comic-storyboard/build",
            json={"preset_id": "urban_reversal", "premise": "被当众解雇的实习生其实是公司继承人", "character": "22 岁短发女生，白衬衫", "shot_count": 3},
        )
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["started"] is False and out["project"]["aspect"] == "9:16"
        pid = out["project"]["id"]
        assert len(out["project"]["scenes"]) == 3
        assert ctx.storyboards.load(pid)["id"] == pid
        assert calls == []

        # launch 未传 start：只保存，不启动现有成片 pipeline
        r = c.post("/api/v2/oneclick/comic-storyboard/launch", json={"preset_id": "mystery_thriller"})
        assert r.status_code == 200 and r.json()["started"] is False
        time.sleep(0.05)
        assert calls == []

        # launch 明确 start=true：启动现有 runner
        r = c.post("/api/v2/oneclick/comic-storyboard/launch", json={"preset_id": "mystery_thriller", "start": True})
        assert r.status_code == 200, r.text
        out2 = r.json()
        assert out2["started"] is True
        pid2 = out2["project"]["id"]
        deadline = time.time() + 1.5
        while time.time() < deadline and not calls:
            time.sleep(0.02)
        assert calls == [pid2]

        # 未知 preset → 400
        assert c.post("/api/v2/oneclick/comic-storyboard/build", json={"preset_id": "nope"}).status_code == 400


def test_oneclick_routes_require_lan_auth_on_non_loopback(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    with TestClient(app, client=("192.168.1.20", 5555)) as ext:
        assert ext.get("/api/v2/oneclick/camera-presets").status_code == 401
        assert ext.get("/api/v2/oneclick/comic-presets").status_code == 401
        assert ext.post("/api/v2/oneclick/camera-move/build", json={}).status_code == 401
        assert ext.post("/api/v2/oneclick/camera-move/launch", json={}).status_code == 401
        assert ext.post("/api/v2/oneclick/comic-storyboard/build", json={}).status_code == 401
        assert ext.post("/api/v2/oneclick/comic-storyboard/launch", json={}).status_code == 401


# ============================================================
# 6) storyboard 对 fasth3_omni 的 Ref2VA 识别（增量修补）
# ============================================================
def test_storyboard_prompt_recognizes_fasth3_omni_as_ref2va():
    proj = storyboard.new_project(
        title="omni",
        script="雨夜街头，女主回头。",
        character={"name": "小兰", "prompt_en": "1girl, black coat", "subject_definition": "<Subject 1> is a girl in a black coat."},
        video={"model_type": "minimax_h3_fasth3_omni"},
    )
    sc = proj["scenes"][0]
    sc["camera_motion_en"] = "slow dolly-in: the camera glides forward; intensity: steady"
    sc["subtitle"] = "别回头。"
    p = storyboard.build_video_prompt(sc, proj, "minimax_h3_fasth3_omni")
    assert storyboard.validate_ref2va_sections(p)
    assert "slow dolly-in: the camera glides forward" in p
    assert sc["subtitle"] in p
    # 老 FL2VA 模型不受影响
    p2 = storyboard.build_video_prompt(sc, proj, "minimax_h3_fl2va_pruned")
    assert "<Picture 1> belongs to [Shot 1] at 0.00 seconds." in p2
    assert "slow dolly-in: the camera glides forward" in p2


async def test_storyboard_runner_fasth3_omni_sends_character_ref(tmp_path):
    store = storyboard.StoryboardStore(tmp_path / "data")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    image_calls: list[dict] = []
    video_calls: list[dict] = []

    async def fake_image(req):
        image_calls.append(req)
        p = out_dir / f"img_{len(image_calls)}.png"
        p.write_bytes(real_png())
        return {"ok": True, "path": str(p), "job_id": "img1"}

    async def fake_video(req):
        video_calls.append(req)
        p = out_dir / f"vid_{len(video_calls)}.mp4"
        p.write_bytes(b"FAKEVIDEO")
        return {"ok": True, "path": str(p), "job_id": "vid1"}

    ref = tmp_path / "ref.png"
    ref.write_bytes(real_png())
    proj = oc.expand_comic_preset(
        "urban_reversal",
        premise="被当众轻视的实习生亮出底牌",
        character="25 岁短发男生，黑色卫衣",
        shot_count=3,
    )
    proj["character"]["ref_image_path"] = str(ref)
    store.save(proj)
    runner = storyboard.StoryboardRunner(store, None, image_fn=fake_image, video_fn=fake_video)
    res = await runner.run(proj["id"])
    assert res["ok"] and res["status"] == "done"
    assert len(image_calls) == 3 and len(video_calls) == 3
    # 首帧图提示词：角色 + 风格锁前缀 + 梗概
    assert oc.get_comic_preset("urban_reversal")["style_lock_prefix"] in image_calls[0]["prompt"]
    assert oc.get_comic_preset("urban_reversal")["character_lock_prefix"] in image_calls[0]["prompt"]
    assert "被当众轻视的实习生亮出底牌" in image_calls[0]["prompt"]
    # 视频请求：FastH3-Omni + profile 4 + Ref2VA 角色参考图 + 六段式运镜提示词
    v0 = video_calls[0]
    assert v0["model_type"] == "minimax_h3_fasth3_omni" and v0["profile"] == "4"
    assert "ref_images_b64" in v0 and len(v0["ref_images_b64"]) == 1
    assert v0["video_prompt_type"] == "I"
    assert storyboard.validate_ref2va_sections(v0["prompt"])
    cam = oc.get_camera_preset(proj["comic"]["camera_sequence"][0])
    assert cam["motion_prompt_en"] in v0["prompt"]


# ============================================================
# 7) 前端接线
# ============================================================
def test_frontend_wires_oneclick_endpoints_and_elements():
    for endpoint in (
        "/api/v2/oneclick/camera-presets",
        "/api/v2/oneclick/comic-presets",
        "/api/v2/oneclick/camera-move/build",
        "/api/v2/oneclick/camera-move/launch",
        "/api/v2/oneclick/comic-storyboard/build",
        "/api/v2/oneclick/comic-storyboard/launch",
    ):
        assert endpoint in JS, endpoint
    for html_id in (
        "tab-oneclick",
        "ocCameraCards",
        "ocComicCards",
        "ocIntensity",
        "ocDuration",
        "ocResolution",
        "ocStepsLocked",
        "ocSeed",
        "ocFirstFrame",
        "ocFirstFramePath",
        "ocSubject",
        "btnOcCameraLaunch",
        "btnOcCameraPreview",
        "ocCameraOut",
        "ocPremise",
        "ocCharacter",
        "ocShotCount",
        "btnOcComicBuild",
        "btnOcComicOpen",
        "ocComicStart",
        "ocComicOut",
        "ocComicExtra",
    ):
        assert f'id="{html_id}"' in HTML, html_id
    assert 'data-tab="oneclick"' in HTML
    # v4.3.0：FastH3-Omni pruned 步数写死 8，不再暴露可编辑的假步数选项
    assert 'id="ocSteps"' not in HTML
    assert "锁定 8 步" in HTML and "固定 8 步蒸馏" in HTML
    assert "一键出片" in HTML and "一键生成漫剧分镜" in HTML
    assert "V2V" in HTML and "image_refs" in HTML  # 诚实说明 + 契约明示
    assert 'value="minimax_h3_fasth3_omni"' in HTML
