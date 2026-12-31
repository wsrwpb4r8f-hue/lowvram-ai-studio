"""v4.3.0 骨架回归测试（本地开发版，未发布）。

覆盖：
1. SDXL 默认引用清零（模板 / 模型中心推荐清单 / 一键模板 / 前端引擎下拉），旧配置兼容读取仍在；
2. 32 张全链路提示词卡片完整加载、结构合规、只读 API + LAN 鉴权 + 前端一键填入接线；
3. Qwen-Image-Edit-2511 工作流节点链（FluxKontextMultiReferenceLatentMethod / shift=3.1 / CFG 3~4 / 步数 20–40）；
4. SeedVR2 3B 原生放大（1 步 / CFG=1、tiled 512/128、Split auto、4n+1 校验、color_correction_method 强制 lab 不得 none）；
5. RIFE v4.26 校验常量；Qwen3-TTS 1.7B 5 位中文音色 / bfloat16+sdpa / 24kHz 升 48kHz + loudnorm / GpuMutex 严格串行；
6. 2026-12-31 真机回填：Qwen-Image-Edit-2511 / Kokoro v1.1-zh / flux3 默认步数 / SeedVR2 3B 放大 / RIFE v4.26 补帧
   转正 verified_real_device；仅 Qwen3-TTS 推理未回传，仍诚实标 pending_real_device_test。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import __version__, audio_pipeline as ap, oneclick_templates as oc, prompt_cards as pc, v43_presets as v43
from app.audio_pipeline import AudioPipeline, AudioRegistry, QWEN_SPEAKERS, TTS_SPECS
from app.config import VERSION
from app.model_center import LEGACY_COMPAT_MODEL_KEYS, build_catalog
from app.server import AppContext, create_app
from app.templates import MODEL_FACTS, TEMPLATES, get_template, required_model_files
from app.video_post import OP_SPECS, VideoPostProcessor
from app.workflows import (
    WorkflowError,
    build_qwen_image_edit_2511,
    build_seedvr2_upscale,
    validate_workflow,
    workflow_model_refs,
)

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")

EXPECTED_CAT_COUNTS = {"image": 8, "camera": 10, "comic": 7, "audio": 5, "guide": 2}
EXPECTED_VOICES = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric"]


def make_wav(path: Path, seconds: float = 0.5, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(seconds * sr)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * n)


# ============================================================
# 0) 版本
# ============================================================
def test_version_is_4_3_2():
    assert __version__ == "4.3.2" and VERSION == "4.3.2"
    assert "v4.3.2" in HTML


# ============================================================
# 1) SDXL 默认引用清零（兼容字段仍可读）
# ============================================================
def test_sdxl_default_references_cleared(cfg):
    # 默认生图模板：没有任何 SDXL 引擎 / 模型 / 回退推荐
    for t in TEMPLATES:
        assert t["engine"] != "sdxl", t["id"]
        assert t["model_key"] not in ("sdxl_base", "animagine_xl_4"), t["id"]
        assert t["fallback_model_keys"] == [], t["id"]
    assert {t["engine"] for t in TEMPLATES} == {"flux2_klein"}

    # 模型中心默认下载推荐清单不再出现 SDXL
    cat = build_catalog(cfg)
    keys = {i["key"] for i in cat}
    for legacy in LEGACY_COMPAT_MODEL_KEYS:
        assert legacy not in keys
    assert not any("sdxl" in k.lower() or "animagine" in k.lower() for k in keys)
    assert not any("sdxl" in (i.get("name") or "").lower() for i in cat)

    # 一键模板（运镜 / 漫剧）不指向 SDXL
    oc_dump = json.dumps(oc.list_camera_presets() + oc.list_comic_presets(), ensure_ascii=False).lower()
    assert "sdxl" not in oc_dump
    for p in oc.list_comic_presets():
        assert p["style_id"] in {t["id"] for t in TEMPLATES}

    # 前端生图引擎下拉不再提供 SDXL；LoRA 架构筛选仅保留旧兼容标注
    m = re.search(r'<select id="imgEngine">(.*?)</select>', HTML, re.S)
    assert m and "sdxl" not in m.group(1).lower()
    assert '<option value="sdxl">SDXL</option>' not in HTML
    assert "SDXL（旧兼容）" in HTML

    # 旧配置兼容字段仍在：读旧配置不报错、旧 SDXL 模板字典仍能列出模型文件
    assert MODEL_FACTS["sdxl_base"]["legacy_compat"] is True
    assert MODEL_FACTS["animagine_xl_4"]["legacy_compat"] is True
    assert cfg.get("comfyui.model_files.sdxl_checkpoint") == ""
    legacy = {"id": "legacy_sdxl", "engine": "sdxl", "model_key": "sdxl_base"}
    req = required_model_files(legacy, cfg)
    assert req[0]["role"] == "checkpoint" and req[0]["folder"] == "checkpoints"


# ============================================================
# 2) 32 张全链路提示词卡片
# ============================================================
def test_prompt_cards_loaded_and_structured():
    cards = pc.list_cards()
    assert len(cards) == 32
    assert len({c["id"] for c in cards}) == 32
    counts = {}
    for c in cards:
        counts[c["cat"]] = counts.get(c["cat"], 0) + 1
    assert counts == EXPECTED_CAT_COUNTS
    required = {"id", "cat", "cat_label", "title", "param", "prompt", "note", "fill_target", "fill_target_label", "fill_tab"}
    for c in cards:
        assert required <= set(c), c.get("id")
        for k in ("id", "cat", "cat_label", "title", "param", "prompt", "fill_target", "fill_target_label", "fill_tab"):
            assert isinstance(c[k], str) and c[k].strip(), (c.get("id"), k)
        assert c["cat"] in pc.CAT_LABELS
        assert c["fill_target"] in pc.FILL_TARGETS
        assert pc.FILL_TARGETS[c["fill_target"]]["tab"] == c["fill_tab"]
        # 目标提示词框在 index.html 里真实存在（一键填入可落地）
        assert f'id="{c["fill_target"]}"' in HTML, c["fill_target"]
    summary = pc.summary()
    assert summary["total"] == 32 and summary["schema"] == pc.SCHEMA and summary["readonly"] is True
    assert {c["id"]: c["count"] for c in summary["categories"]} == EXPECTED_CAT_COUNTS

    # 过滤与深拷贝
    assert len(pc.list_cards(cat="comic")) == 7
    assert len(pc.list_cards(q="Kodak")) >= 1
    assert all("kodak" in (c["title"] + c["prompt"]).lower() for c in pc.list_cards(q="Kodak"))
    first = pc.list_cards()[0]
    first["title"] = "被改了"
    assert pc.list_cards()[0]["title"] != "被改了"
    assert pc.get_card("img-real-1")["cat"] == "image"
    with pytest.raises(KeyError):
        pc.get_card("nope")
    with pytest.raises(KeyError):
        pc.list_cards(cat="nope")


def test_prompt_cards_api_and_lan_auth(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    with TestClient(app) as c:
        r = c.get("/api/v2/prompt-cards")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True and body["readonly"] is True
        assert body["summary"]["total"] == 32 and len(body["items"]) == 32
        assert body["filtered"] == 32

        r = c.get("/api/v2/prompt-cards?cat=comic")
        assert r.status_code == 200 and r.json()["filtered"] == 7
        assert all(i["cat"] == "comic" for i in r.json()["items"])

        r = c.get("/api/v2/prompt-cards?q=FLUX")
        assert r.status_code == 200 and r.json()["filtered"] >= 1
        assert all("flux" in json.dumps(i, ensure_ascii=False).lower() for i in r.json()["items"])

        assert c.get("/api/v2/prompt-cards?cat=nope").status_code == 400
        r = c.get("/api/v2/prompt-cards/img-real-1")
        assert r.status_code == 200 and r.json()["card"]["cat"] == "image"
        assert c.get("/api/v2/prompt-cards/not-a-card").status_code == 404
        # 只读：没有写接口
        assert c.post("/api/v2/prompt-cards", json={}).status_code in (404, 405)

    with TestClient(app, client=("192.168.1.20", 5555)) as ext:
        assert ext.get("/api/v2/prompt-cards").status_code == 401
        assert ext.get("/api/v2/prompt-cards/img-real-1").status_code == 401


def test_frontend_prompt_cards_ui_wired():
    for html_id in ("pcCatTabs", "pcQuery", "pcCount", "pcGrid"):
        assert f'id="{html_id}"' in HTML, html_id
    assert "32 张全链路提示词卡片" in HTML
    assert '"/api/v2/prompt-cards"' in JS
    assert "function fillPromptCard" in JS and "pcFilteredCards" in JS
    assert "data-pc-fill" in JS and "data-pc-copy" in JS
    assert "c.fill_target" in JS and "c.fill_tab" in JS
    # v4.3.2 修复（用户反馈：创作工具「提示词库与收藏」为空）：32 张卡从「一键模板」搬到「创作工具 → 提示词库与收藏」，打开工具页签立刻加载
    tools_start = HTML.index('id="tab-tools"')
    tools_end = HTML.index("</section>", tools_start)
    tools_html = HTML[tools_start:tools_end]
    for html_id in ("pcCatTabs", "pcQuery", "pcCount", "pcGrid"):
        assert f'id="{html_id}"' in tools_html, html_id
    one_start = HTML.index('id="tab-oneclick"')
    one_end = HTML.index("</section>", one_start)
    one_html = HTML[one_start:one_end]
    assert 'id="pcGrid"' not in one_html
    assert 'id="btnOpenPromptLib"' in one_html
    assert 'if (b.dataset.tab === "tools") { loadLibrary(); loadCharacters(); loadPromptCards(); loadWildcardLibs(); }' in JS
    assert "loadOneclick" in JS and JS.index("async function loadPromptCards") > 0
    # 前端接收藏接口 / 收藏筛选 / 新接口
    assert "/api/library/cards" in JS and "togglePcFavorite" in JS
    assert "data-pc-fav" in JS and "PC_FAV_CAT" in JS
    assert "btnOpenPromptLib" in JS
    # 五类标签齐全（声音对白）
    assert "声音对白" in HTML


def test_library_builtin_cards_on_fresh_empty_data_dir(cfg):
    """创作工具「提示词库与收藏」：没有本地 library.json 的全新数据目录启动也立刻有 32 张内置卡。"""
    data_dir = Path(cfg.get("paths.data_dir"))
    assert not (data_dir / "library.json").exists()
    app = create_app(ctx=AppContext(cfg))
    with TestClient(app) as c:
        r = c.get("/api/library/cards")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True and body["builtin"] is True and body["readonly"] is True
        assert body["total"] == 32 and body["filtered"] == 32 and len(body["items"]) == 32
        assert body["favorites"] == 0
        assert body["summary"]["total"] == 32
        cats = {x["id"]: x for x in body["categories"]}
        assert set(cats) == set(pc.CAT_ORDER) == {"image", "camera", "comic", "audio", "guide"}
        assert all(x["count"] > 0 for x in cats.values())
        assert sum(x["count"] for x in body["categories"]) == 32
        assert cats["audio"]["label"] == "声音对白"
        required = {"id", "cat", "cat_label", "title", "param", "prompt", "note", "fill_target", "fill_target_label", "fill_tab", "favorite", "builtin"}
        for it in body["items"]:
            assert required <= set(it), it.get("id")
            assert it["favorite"] is False and it["builtin"] is True
            assert it["prompt"].strip() and it["title"].strip() and it["note"].strip()
            assert f'id="{it["fill_target"]}"' in HTML, it["fill_target"]
        # 分类 / 搜索 / 只看收藏 筛选均可用
        assert c.get("/api/library/cards?cat=comic").json()["filtered"] == 7
        assert c.get("/api/library/cards?cat=nope").status_code == 400
        assert c.get("/api/library/cards?q=Kodak").json()["filtered"] >= 1
        fav = c.get("/api/library/cards?favorite=true").json()
        assert fav["filtered"] == 0 and fav["items"] == []
        # 只读读取不会凭空写出 library.json
        assert not (data_dir / "library.json").exists()
    # LAN 外部访问同样要鉴权
    with TestClient(app, client=("192.168.1.20", 5555)) as ext:
        assert ext.get("/api/library/cards").status_code == 401
        assert ext.post("/api/library/cards/img-real-1/favorite").status_code == 401


def test_library_card_favorites_persist_and_keep_builtin(cfg):
    """收藏 / 取消收藏持久化：不复制不删除内置卡，不动用户提示词，重启后仍在。"""
    app = create_app(ctx=AppContext(cfg))
    with TestClient(app) as c:
        r = c.post("/api/library/cards/img-real-1/favorite")
        assert r.status_code == 200, r.text
        assert r.json()["favorite"] is True and r.json()["card"]["id"] == "img-real-1"
        assert r.json()["card"]["favorite"] is True and r.json()["card"]["builtin"] is True
        fav = c.get("/api/library/cards?favorite=true").json()
        assert [x["id"] for x in fav["items"]] == ["img-real-1"] and fav["favorites"] == 1
        # 用户手动保存一条提示词：内置 32 张和收藏都不受影响
        p = c.post("/api/library/prompts", json={"text": "my own prompt", "title": "我的收藏"}).json()
        assert c.get("/api/library/cards").json()["filtered"] == 32
        assert c.post("/api/library/cards/aud-bgm-prompts/favorite").json()["favorite"] is True
        assert c.post("/api/library/cards/not-a-card/favorite").status_code == 404
    # library.json 只存收藏 id，不内嵌卡片本体
    lib = json.loads((Path(cfg.get("paths.data_dir")) / "library.json").read_text(encoding="utf-8"))
    assert lib["card_favorites"] == ["img-real-1", "aud-bgm-prompts"]
    assert len(lib["prompts"]) == 1
    # 模拟重启：收藏持久、内置卡 32 张完整、内容未变、用户提示词还在
    app2 = create_app(ctx=AppContext(cfg))
    with TestClient(app2) as c2:
        body = c2.get("/api/library/cards").json()
        assert body["total"] == 32 and len(body["items"]) == 32 and body["favorites"] == 2
        assert {x["id"] for x in c2.get("/api/library/cards?favorite=true").json()["items"]} == {"img-real-1", "aud-bgm-prompts"}
        assert all(not x["favorite"] for x in body["items"] if x["id"] not in {"img-real-1", "aud-bgm-prompts"})
        assert c2.get("/api/library/cards/img-real-1").json()["card"]["prompt"] == pc.get_card("img-real-1")["prompt"]
        # 取消收藏也能持久化
        assert c2.post("/api/library/cards/img-real-1/favorite").json()["favorite"] is False
        prompts = c2.get("/api/library/prompts").json()["items"]
        assert len(prompts) == 1 and prompts[0]["text"] == "my own prompt"
    with TestClient(create_app(ctx=AppContext(cfg))) as c3:
        assert c3.get("/api/library/cards?favorite=true").json()["favorites"] == 1
        assert {x["id"] for x in c3.get("/api/library/cards?favorite=true").json()["items"]} == {"aud-bgm-prompts"}
        assert len(c3.get("/api/library/cards").json()["items"]) == 32


def test_library_cards_survive_bad_local_json(cfg):
    """本地 library.json 残缺 / 旧收藏 id 失效：依旧不丢 32 张内置卡，只保留有效收藏。"""
    data_dir = Path(cfg.get("paths.data_dir"))
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "library.json").write_text(json.dumps({"prompts": [], "card_favorites": ["gone-card", "img-real-1", "img-real-1"]}), encoding="utf-8")
    with TestClient(create_app(ctx=AppContext(cfg))) as c:
        body = c.get("/api/library/cards").json()
        assert len(body["items"]) == 32 and body["favorites"] == 1
        assert [x["id"] for x in c.get("/api/library/cards?favorite=true").json()["items"]] == ["img-real-1"]
        # 损坏的 JSON 也不崩，照样 32 张
        (data_dir / "library.json").write_text("{not json", encoding="utf-8")
    with TestClient(create_app(ctx=AppContext(cfg))) as c2:
        assert len(c2.get("/api/library/cards").json()["items"]) == 32


# ============================================================
# 3) Qwen-Image-Edit-2511 改图工作流
# ============================================================
def test_qwen_edit_spec_files_and_verified_status():
    spec = v43.QWEN_IMAGE_EDIT_2511
    assert spec["license"] == "Apache-2.0"
    assert spec["status"] == "verified_real_device"
    assert "unverified_note" not in spec
    # 醒目提示：单张约 5 分钟、显存峰值约 7.6GB，避开 WanGP / 游戏
    warn = spec["runtime_warning"]
    assert "5 分钟" in warn and "7.6GB" in warn and "WanGP" in warn and "游戏" in warn
    rd = spec["real_device"]
    assert rd["date"] == "2026-12-31" and rd["outcome"] == "success"
    assert rd["resolution"] == "1024x1024" and rd["steps"] == 20 and rd["cfg"] == 4.0
    assert rd["sampler"] == "euler" and rd["scheduler"] == "simple"
    assert rd["shift"] == 3.1 and rd["cfgnorm_strength"] == 1.0 and rd["seed"] == 42
    assert rd["low_vram"] is True and rd["vae_decode"] == "GPU"
    assert rd["prompt_executed_s"] == 313.74 and rd["vram_peak_gb"] == 7.6
    assert rd["output"].endswith("qwen_edit_pagefile_test_00001_.png") and rd["output_bytes"] == 1551334
    assert "PagefileOnOsVolume=1" in rd["root_cause"] and "48.4GB" in rd["root_cause"]
    # 失败历史保留（诚实记账）
    hist = spec["real_device_history"]
    assert hist[0]["outcome"] == "disconnected" and hist[0]["vram_peak_gb"] == 7.4
    assert hist[1]["outcome"] == "vae_decode_crash"
    assert any("WanGP" in g and "7.6GB" in g for g in spec["gotchas"])
    files = {f["role"]: f for f in spec["files"]}
    assert files["unet"]["filename"] == "qwen-image-edit-2511-Q4_K_M.gguf"
    assert files["unet"]["size_gb"] == 12.84 and files["unet"]["folder"] == "ComfyUI/models/unet/"
    assert files["clip"]["filename"] == "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    assert files["clip"]["size_gb"] == 9.38 and files["clip"]["folder"] == "ComfyUI/models/text_encoders/"
    assert any(a["filename"].endswith("nvfp4.safetensors") and a["size_gb"] == 6.11 for a in files["clip"]["alternatives"])
    assert files["vae"]["filename"] == "qwen_image_vae.safetensors"
    assert files["vae"]["size_gb"] == 0.25 and files["vae"]["folder"] == "ComfyUI/models/vae/"
    params = spec["params"]
    assert params["shift"] == 3.1 and params["cfgnorm_strength"] == 1.0
    assert params["clip_type"] == "qwen_image"
    assert params["reference_latents_method"] == "index_timestep_zero"
    assert params["steps_range"] == [20, 40] and params["cfg_range"] == [3.0, 4.0]
    assert params["steps_default"] == 20 and params["cfg_default"] == 4.0
    assert params["steps_status"] == "verified_real_device"
    assert params["verified_steps"] == 20 and params["verified_cfg"] == 4.0
    assert params["verified_low_vram"] is True


def test_qwen_edit_workflow_node_chain():
    wf = build_qwen_image_edit_2511(
        unet_gguf="qwen-image-edit-2511-Q4_K_M.gguf",
        clip="qwen_2.5_vl_7b_fp8_scaled.safetensors",
        vae="qwen_image_vae.safetensors",
        image_name="lvstudio/in.png",
        prompt="把背景换成雪山",
        negative="",
        seed=7,
    )
    validate_workflow(wf)
    classes = [n["class_type"] for n in wf.values()]
    for need in (
        "UnetLoaderGGUF",
        "CLIPLoader",
        "VAELoader",
        "LoadImage",
        "ImageScaleToTotalPixels",
        "ModelSamplingAuraFlow",
        "CFGNorm",
        "TextEncodeQwenImageEditPlus",
        "FluxKontextMultiReferenceLatentMethod",
        "VAEEncode",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    ):
        assert need in classes, need

    clip = [n for n in wf.values() if n["class_type"] == "CLIPLoader"][0]
    assert clip["inputs"]["type"] == "qwen_image"
    scale = [n for n in wf.values() if n["class_type"] == "ImageScaleToTotalPixels"][0]
    assert scale["inputs"]["upscale_method"] == "lanczos" and scale["inputs"]["megapixels"] == 1.0
    aura = [n for n in wf.values() if n["class_type"] == "ModelSamplingAuraFlow"][0]
    assert aura["inputs"]["shift"] == 3.1
    cfgn = [n for n in wf.values() if n["class_type"] == "CFGNorm"][0]
    assert cfgn["inputs"]["strength"] == 1.0 and cfgn["inputs"]["pre_cfg"] is False
    assert cfgn["inputs"]["model"] == [aura_id := next(k for k, v in wf.items() if v is aura), 0]

    # 正 / 负 TextEncodeQwenImageEditPlus 都经过 FluxKontextMultiReferenceLatentMethod(index_timestep_zero)
    encodes = {k: n for k, n in wf.items() if n["class_type"] == "TextEncodeQwenImageEditPlus"}
    methods = {k: n for k, n in wf.items() if n["class_type"] == "FluxKontextMultiReferenceLatentMethod"}
    assert len(encodes) == 2 and len(methods) == 2
    for n in methods.values():
        assert n["inputs"]["reference_latents_method"] == "index_timestep_zero"
        src_id = n["inputs"]["conditioning"][0]
        assert wf[src_id]["class_type"] == "TextEncodeQwenImageEditPlus"
    pos_id = {n["inputs"]["conditioning"][0] for n in methods.values()}
    assert pos_id == set(encodes.keys())

    ks = [n for n in wf.values() if n["class_type"] == "KSampler"][0]
    assert ks["inputs"]["steps"] == 20 and ks["inputs"]["cfg"] == 4.0
    assert ks["inputs"]["sampler_name"] == "euler" and ks["inputs"]["scheduler"] == "simple"
    assert ks["inputs"]["denoise"] == 1.0
    assert wf[ks["inputs"]["positive"][0]]["class_type"] == "FluxKontextMultiReferenceLatentMethod"
    assert wf[ks["inputs"]["negative"][0]]["class_type"] == "FluxKontextMultiReferenceLatentMethod"

    refs = workflow_model_refs(wf)
    assert refs["unet"] == ["qwen-image-edit-2511-Q4_K_M.gguf"]
    assert refs["clip"] == ["qwen_2.5_vl_7b_fp8_scaled.safetensors"]
    assert refs["vae"] == ["qwen_image_vae.safetensors"]


def test_qwen_edit_reference_images_and_param_guards():
    wf = build_qwen_image_edit_2511(
        unet_gguf="u.gguf",
        clip="c.safetensors",
        vae="v.safetensors",
        image_name="a.png",
        prompt="p",
        seed=1,
        extra_images=["b.png", "c.png"],
    )
    validate_workflow(wf)
    for n in [n for n in wf.values() if n["class_type"] == "TextEncodeQwenImageEditPlus"]:
        assert {"image1", "image2", "image3"} <= set(n["inputs"])
    with pytest.raises(WorkflowError):
        build_qwen_image_edit_2511(
            unet_gguf="u.gguf", clip="c.safetensors", vae="v.safetensors",
            image_name="a.png", prompt="p", extra_images=["b.png", "c.png", "d.png"],
        )
    # 步数 20–40，CFG 3~4：越界都拒绝（1 / 7+ 必烧图）；None 取真机实测默认 20 步 / CFG 4.0
    assert v43.validate_qwen_edit_steps(None) == 20
    assert v43.validate_qwen_edit_steps(20) == 20 and v43.validate_qwen_edit_steps(40) == 40
    for bad in (19, 41):
        with pytest.raises(ValueError):
            v43.validate_qwen_edit_steps(bad)
    assert v43.validate_qwen_edit_cfg(None) == 4.0
    assert v43.validate_qwen_edit_cfg(3.0) == 3.0 and v43.validate_qwen_edit_cfg(4.0) == 4.0
    for bad in (1, 2.9, 4.1, 7):
        with pytest.raises(ValueError):
            v43.validate_qwen_edit_cfg(bad)
    with pytest.raises(ValueError):
        build_qwen_image_edit_2511(unet_gguf="u", clip="c", vae="v", image_name="a", prompt="p", cfg=7)
    with pytest.raises(ValueError):
        build_qwen_image_edit_2511(unet_gguf="u", clip="c", vae="v", image_name="a", prompt="p", steps=10)


# ============================================================
# 4) SeedVR2 3B 原生放大
# ============================================================
def test_seedvr2_workflow_locked_params():
    wf = build_seedvr2_upscale(video_file="in.mp4", seed=123)
    validate_workflow(wf)
    classes = {n["class_type"] for n in wf.values()}
    for need in ("SeedVR2Preprocess", "SeedVR2Conditioning", "SeedVR2TemporalChunk", "SeedVR2TemporalMerge", "SeedVR2PostProcessing"):
        assert need in classes, need
    ks = [n for n in wf.values() if n["class_type"] == "KSampler"][0]
    assert ks["inputs"]["steps"] == 1 and ks["inputs"]["cfg"] == 1.0
    assert ks["inputs"]["sampler_name"] == "euler" and ks["inputs"]["scheduler"] == "simple" and ks["inputs"]["denoise"] == 1.0
    for cls in ("VAEEncodeTiled", "VAEDecodeTiled"):
        n = [x for x in wf.values() if x["class_type"] == cls][0]
        assert n["inputs"]["tile_size"] == 512 and n["inputs"]["overlap"] == 128
        assert n["inputs"]["temporal_size"] == 64 and n["inputs"]["temporal_overlap"] == 8
    chunk = [n for n in wf.values() if n["class_type"] == "SeedVR2TemporalChunk"][0]
    assert chunk["inputs"]["chunking_mode"] == "auto"
    post = [n for n in wf.values() if n["class_type"] == "SeedVR2PostProcessing"][0]
    assert post["inputs"]["color_correction_method"] == "lab"
    assert post["inputs"]["color_correction_method"] != "none"
    refs = workflow_model_refs(wf)
    assert refs["unet"] == ["seedvr2_3b_int8_convrot.safetensors"]
    assert refs["vae"] == ["seedvr2_ema_vae_fp16.safetensors"]
    spec = v43.SEEDVR2_3B
    assert spec["status"] == "verified_real_device"
    assert "unverified_note" not in spec and "verified_note" in spec
    files = {f["role"]: f for f in spec["files"]}
    assert files["unet"]["size_gb"] == 3.46 and any(a["size_gb"] == 2.00 for a in files["unet"]["alternatives"])
    assert files["vae"]["size_gb"] == 0.501
    assert spec["params"]["tile_size"] == 512 and spec["params"]["overlap"] == 128
    assert spec["params"]["color_correction_method"] == "lab"


def test_seedvr2_color_correction_and_4n_plus_1_validation():
    wf = build_seedvr2_upscale(video_file="in.mp4", color_correction_method="wavelet")
    post = [n for n in wf.values() if n["class_type"] == "SeedVR2PostProcessing"][0]
    assert post["inputs"]["color_correction_method"] == "wavelet"
    with pytest.raises(ValueError):
        build_seedvr2_upscale(video_file="in.mp4", color_correction_method="none")
    with pytest.raises(ValueError):
        v43.choose_color_correction_method("hsv")
    assert v43.choose_color_correction_method(None) == "lab"
    assert v43.choose_color_correction_method("") == "lab"

    for good in (1, 5, 9, 13, 17, 21, 25):
        assert v43.validate_frames_per_chunk(good) == good
    for bad in (0, 2, 4, 6, 8, 10, 22):
        with pytest.raises(ValueError):
            v43.validate_frames_per_chunk(bad)
    assert v43.seedvr2_chunk_inputs("auto") == {"chunking_mode": "auto"}
    manual = v43.seedvr2_chunk_inputs("manual", 13)
    assert manual["chunking_mode"] == "manual" and 13 in manual.values()
    with pytest.raises(ValueError):
        v43.seedvr2_chunk_inputs("manual", 6)
    with pytest.raises(ValueError):
        v43.seedvr2_chunk_inputs("crazy")

    wf2 = build_seedvr2_upscale(video_file="in.mp4", chunking_mode="manual", frames_per_chunk=21)
    validate_workflow(wf2)
    chunk = [n for n in wf2.values() if n["class_type"] == "SeedVR2TemporalChunk"][0]
    assert chunk["inputs"]["chunking_mode"] == "manual" and 21 in chunk["inputs"].values()
    with pytest.raises(ValueError):
        build_seedvr2_upscale(video_file="in.mp4", chunking_mode="manual", frames_per_chunk=8)


# ============================================================
# 5) RIFE v4.26
# ============================================================
def test_rife_v4_26_checksum_and_catalog(cfg, tmp_path):
    spec = v43.RIFE_V4_26
    assert spec["file"] == "rife4.26.pkl" and spec["size_mb"] == 24.6
    assert spec["sha256"] == "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
    assert spec["status"] == "verified_real_device"
    assert "真机" in spec["verified_note"]
    miss = v43.verify_rife_file(tmp_path / "nope.pkl")
    assert miss["ok"] is False and miss["match"] is False and miss["unverified"] is True
    f = tmp_path / "rife4.26.pkl"
    data = b"not-the-real-rife-file"
    f.write_bytes(data)
    res = v43.verify_rife_file(f)
    assert res["actual"] == hashlib.sha256(data).hexdigest()
    assert res["expected"] == v43.RIFE_V4_26_SHA256
    assert res["match"] is False and res["ok"] is False and res["unverified"] is True

    cat = VideoPostProcessor(cfg).catalog()
    assert len(cat["items"]) == len(OP_SPECS)
    assert cat["rife_v4_26"]["sha256"] == v43.RIFE_V4_26_SHA256
    assert cat["rife_v4_26"]["status"] == "verified_real_device"
    assert cat["seedvr2_3b"]["status"] == "verified_real_device"
    assert "实测通过" in cat["note"] and "待补核" in cat["note"]


# ============================================================
# 6) Qwen3-TTS 1.7B-CustomVoice / Kokoro v1.1-zh
# ============================================================
def test_qwen3_tts_spec_voices_and_defaults(cfg):
    spec = v43.QWEN3_TTS_17B_CUSTOMVOICE
    assert spec["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert spec["load_params"] == {"dtype": "torch.bfloat16", "attn_implementation": "sdpa"}
    assert [v["id"] for v in spec["voices"]] == EXPECTED_VOICES and len(spec["voices"]) == 5
    assert spec["native_audio"] == {"sample_rate": 24000, "channels": 1}
    assert spec["mix"]["sample_rate"] == 48000 and "loudnorm=I=-16" in spec["mix"]["loudnorm"]
    assert "1.7B" in spec["instruct_note"] and "0.6B" in spec["instruct_note"]
    assert "GpuMutex" in spec["serial"] and spec["status"] == "pending_real_device_test"
    # #238 口径：Kokoro v1.1-zh 已是正式中文配音路线，不阻塞 v4.3.0，如实写清未实测
    assert "Kokoro" in spec["unverified_note"] and "不阻塞" in spec["unverified_note"]

    assert [v["id"] for v in QWEN_SPEAKERS] == EXPECTED_VOICES
    q = TTS_SPECS["qwen3_tts"]
    assert q["model_default"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert q["load_params"]["attn_implementation"] == "sdpa" and q["load_params"]["dtype"] == "torch.bfloat16"
    assert "0.6B" in q["instruct_note"]
    assert q["native_sample_rate"] == 24000 and q["mix_sample_rate"] == 48000
    assert q["loudnorm"] == ap.LOUDNORM == "loudnorm=I=-16:TP=-1.5:LRA=11"
    assert "GpuMutex" in q["serial"]

    assert cfg.get("audio.qwen.model") == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert cfg.get("audio.qwen.attn") == "sdpa" and cfg.get("audio.qwen.dtype") == "bfloat16"
    assert v43.instruct_supported_by("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice") is True
    assert v43.instruct_supported_by("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice") is False
    kok = v43.KOKORO_V1_1_ZH
    assert kok["repo"] == "hexgrad/Kokoro-82M-v1.1-zh" and kok["kind"] == "cpu"
    assert kok["license"] == "Apache-2.0" and kok["mix"]["sample_rate"] == 48000


def test_qwen3_tts_request_uses_bf16_sdpa_24k(cfg, tmp_path):
    cfg.set("audio.qwen.python", sys.executable)
    captured = {}

    def runner(cmd, timeout=0):
        req_path = Path(cmd[-1])
        req = json.loads(req_path.read_text(encoding="utf-8"))
        captured.update(req)
        make_wav(Path(req["out"]), 0.4, 24000)
        return {"returncode": 0, "stdout": json.dumps({"ok": True, "out": req["out"], "sample_rate": 24000}), "stderr": ""}

    reg = AudioRegistry(cfg, run_fn=runner, probe_fn=lambda p: {"ok": True, "duration_s": 0.4, "sample_rate": 24000})
    assert "qwen3_tts" in reg.tts_status()["available"]
    import asyncio

    out = cfg.data_dir / "v43_tts.wav"
    res = asyncio.run(reg.synthesize("你好，这是一句测试台词", out, voice="Serena", instruct="温柔一点，语速稍慢"))
    assert res["ok"] is True and res["backend"] == "qwen3_tts"
    assert captured["model"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert captured["dtype"] == "bfloat16" and captured["attn"] == "sdpa"
    assert captured["speaker"] == "Serena" and captured["instruct"] == "温柔一点，语速稍慢"
    assert captured["instruct_supported"] is True
    assert captured["native_sample_rate"] == 24000
    assert "tts_qwen3.py" in res["command"]


def test_mix_command_upsamples_48k_and_loudnorm(cfg):
    pipe = AudioPipeline(cfg)
    if not pipe.ffmpeg:
        pipe.ffmpeg = "/usr/bin/ffmpeg"
    cmd = pipe.build_mix_command("video.mp4", "out.mp4", voice_path="voice.wav", loudnorm=True, has_original_audio=False)
    joined = " ".join(cmd)
    assert "aresample=48000" in joined
    assert "sample_rates=48000" in joined
    assert "loudnorm=I=-16:TP=-1.5:LRA=11" in joined
    assert "[1:a]aresample=48000" in joined  # 24kHz 单声道配音 → 48kHz 立体声
    no_norm = " ".join(pipe.build_mix_command("video.mp4", "out.mp4", voice_path="voice.wav", loudnorm=False, has_original_audio=False))
    assert "loudnorm" not in no_norm and "aresample=48000" in no_norm


def test_qwen3_tts_voiceover_goes_through_gpu_mutex(cfg):
    cfg.set("audio.qwen.python", sys.executable)

    def runner(cmd, timeout=0):
        req = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        make_wav(Path(req["out"]), 0.5, 24000)
        return {"returncode": 0, "stdout": json.dumps({"ok": True, "out": req["out"], "sample_rate": 24000}), "stderr": ""}

    reg = AudioRegistry(cfg, run_fn=runner, probe_fn=lambda p: {"ok": True, "duration_s": 0.5, "sample_rate": 24000, "has_audio": True})

    class RecordingMutex:
        def __init__(self):
            self.calls = []

        async def acquire(self, task, *, count=False):
            self.calls.append(("acquire", task, count))
            return [f"显存互斥：占用方切换为 {task}"]

        async def release(self, task=None, *, count=False):
            self.calls.append(("release", task, count))

    mutex = RecordingMutex()
    pipe = AudioPipeline(cfg, mutex=mutex, registry=reg)
    proj = {
        "id": "v43_tts_proj",
        "output": {"transition": "none", "transition_duration": 0.0},
        "scenes": [{"id": "s1", "index": 0, "subtitle": "第一镜的台词", "duration_s": 3.0, "frames": 81}],
    }
    import asyncio

    res = asyncio.run(pipe.voiceover(proj, backend="qwen3_tts", voice="Vivian"))
    assert res["ok"] is True, res
    assert mutex.calls[0] == ("acquire", "audio", True)
    assert ("release", "audio", True) in mutex.calls
    assert res["backend"] == "qwen3_tts"
    assert "显存互斥" in (res.get("mutex") or [""])[0]


# ============================================================
# 7) 预设定版状态（2026-12-31 已清零待测项）
# ============================================================
def test_all_presets_real_device_verified():
    # 2026-12-31 真机回填（#229）：flux3 步数已定版，PENDING_PRESETS 清零
    assert v43.PENDING_PRESETS == []

    # 已真机定稿（verified_real_device）：FastH3-Omni 步数写死 8、flux3 默认 16 步 / 8 步快速档、
    # BUNNY/Combat 权重 0.6
    vkeys = {p["key"]: p for p in v43.VERIFIED_PRESETS}
    assert set(vkeys) == {"fasth3_omni_steps", "flux3_default_steps", "bunny_lora_strength", "combat_lora_strength"}
    for p in v43.VERIFIED_PRESETS:
        assert p["status"] == "verified_real_device"
        assert p["real_device"]["date"] in ("2026-12-30", "2026-12-31")
    assert vkeys["fasth3_omni_steps"]["value"] == 8 and vkeys["fasth3_omni_steps"]["locked"] is True
    assert "8/8" in vkeys["fasth3_omni_steps"]["note"] and "逐字节相同" in vkeys["fasth3_omni_steps"]["note"]
    assert vkeys["bunny_lora_strength"]["value"] == 0.6 and vkeys["combat_lora_strength"]["value"] == 0.6
    assert vkeys["bunny_lora_strength"]["real_device"]["weight_0_seconds"] == 261.5
    assert vkeys["bunny_lora_strength"]["real_device"]["weight_06_seconds"] == 237.1
    assert vkeys["combat_lora_strength"]["real_device"]["weight_0_seconds"] == 422.1
    assert vkeys["combat_lora_strength"]["real_device"]["weight_06_seconds"] == 340.0

    # flux3 步数：8/16/24 步真机对照，默认 16 步，8 步快速档，不推荐 24 步作默认
    f = vkeys["flux3_default_steps"]
    assert f["value"] == 16 and f["quick_steps"] == 8 and f["candidates"] == [8, 16, 24]
    assert f["recommended_max_steps"] == 16
    fr = f["real_device"]
    assert fr["date"] == "2026-12-31"
    assert fr["steady_seconds"] == {"8": 4.2, "16": 8.1, "24": 12.1}
    assert fr["seconds_per_step"] == 0.5
    assert fr["deterministic"] is True and fr["steps_effective"] is True
    assert "sha256" in fr["method"] or "seed" in fr["method"]
    assert "24 步无可见增益" in fr["finding"] or "无可见增益" in fr["finding"]
    assert "16 步" in f["note"] and "8 步" in f["note"] and "24 步" in f["note"]

    assert v43.default_video_lora_weight("BUNNY_Pure_2D_Anime.safetensors") == 0.6
    assert v43.default_video_lora_weight("loras\\minimax_h3\\Combat_v2.safetensors") == 0.6
    assert v43.default_video_lora_weight("some_other.safetensors") is None

    # 默认生图模板的 flux3 步数已按真机对照定版（verified_real_device）
    for t in TEMPLATES:
        assert t["preset_status"] == "verified_real_device"
        assert "16 步" in t["preset_note"] and "8 步" in t["preset_note"]
    assert get_template("realistic")["flux3_default_steps"] == 16
    from app.templates import default_steps_for_family

    for t in TEMPLATES:
        assert default_steps_for_family(t, "flux3") == 16
        assert default_steps_for_family(t, "flux2") == 4

    # 运镜模板（FastH3-Omni）已按真机实测定稿：verified_real_device + 步数锁定 8
    for p in oc.list_camera_presets():
        assert p["preset_status"] == "verified_real_device"
        assert p["steps_status"] == "verified_real_device"
        assert p["steps_locked"] is True and p["steps_fixed"] == 8 and p["recommended_steps"] == 8
        assert "固定 8 步蒸馏" in p["preset_note"]


# ============================================================
# 8) API：v4.3 预设总览 / 工作流预览 / LAN 鉴权
# ============================================================
def test_v43_presets_api_and_lan_auth(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    with TestClient(app) as c:
        r = c.get("/api/v2/v43/presets")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["schema"] == v43.SCHEMA and data["unverified"] is True
        assert data["qwen_image_edit_2511"]["status"] == "verified_real_device"
        assert data["seedvr2_3b"]["status"] == "verified_real_device"
        assert data["rife_v4_26"]["status"] == "verified_real_device"
        assert data["qwen3_tts_1_7b_customvoice"]["status"] == "pending_real_device_test"
        assert data["kokoro_v1_1_zh"]["status"] == "verified_real_device"
        assert data["seedvr2_3b"]["params"]["color_correction_method"] == "lab"
        assert data["seedvr2_3b"]["params"]["color_correction_method"] != "none"
        assert data["rife_v4_26"]["sha256"] == v43.RIFE_V4_26_SHA256
        assert [v["id"] for v in data["qwen3_tts_1_7b_customvoice"]["voices"]] == EXPECTED_VOICES
        assert len(data["pending_presets"]) == 0
        assert {"fasth3_omni_steps", "flux3_default_steps", "bunny_lora_strength", "combat_lora_strength"} == {p["key"] for p in data["verified_presets"]}
        assert all(p["status"] == "verified_real_device" for p in data["verified_presets"])
        flux3 = {p["key"]: p for p in data["verified_presets"]}["flux3_default_steps"]
        assert flux3["value"] == 16 and flux3["quick_steps"] == 8
        assert data["video_lora_folder"] == "loras/minimax_h3/" and data["video_lora_settings_field"] == "activated_loras"
        assert data["real_device_date"] == "2026-12-30"
        assert data["real_device_date_latest"] == "2026-12-31"
        assert data["prompt_cards"]["total"] == 32

        # 工作流预览：Qwen 改图
        r = c.post("/api/v2/workflows/preview", json={"engine": "qwen_image_edit_2511", "params": {"prompt": "换背景"}})
        assert r.status_code == 200, r.text
        assert "FluxKontextMultiReferenceLatentMethod" in r.json()["nodes"]
        assert c.post("/api/v2/workflows/preview", json={"engine": "qwen_image_edit_2511", "params": {"cfg": 7}}).status_code == 400
        assert c.post("/api/v2/workflows/preview", json={"engine": "qwen_image_edit_2511", "params": {"steps": 10}}).status_code == 400

        # 工作流预览：SeedVR2
        r = c.post("/api/v2/workflows/preview", json={"engine": "seedvr2_3b", "params": {}})
        assert r.status_code == 200, r.text
        nodes = r.json()["workflow"]
        post = [n for n in nodes.values() if n["class_type"] == "SeedVR2PostProcessing"][0]
        assert post["inputs"]["color_correction_method"] == "lab"
        assert c.post("/api/v2/workflows/preview", json={"engine": "seedvr2_3b", "params": {"color_correction_method": "none"}}).status_code == 400
        assert c.post("/api/v2/workflows/preview", json={"engine": "seedvr2_3b", "params": {"chunking_mode": "manual", "frames_per_chunk": 6}}).status_code == 400
        assert c.post("/api/v2/workflows/preview", json={"engine": "seedvr2_3b", "params": {"chunking_mode": "manual", "frames_per_chunk": 9}}).status_code == 200

    with TestClient(app, client=("192.168.1.20", 5555)) as ext:
        assert ext.get("/api/v2/v43/presets").status_code == 401
        assert ext.post("/api/v2/workflows/preview", json={"engine": "qwen_image_edit_2511", "params": {}}).status_code == 401


# ============================================================
# 9) 2026-12-30 真机实测回填（#105）：下载校验 / 纯英文缓存 / LoRA 子目录与字段名
# ============================================================
def test_seedvr2_and_rife_real_device_download_constants(cfg, tmp_path):
    from app.config import CACHE_ENV_KEYS  # noqa: F401  (确保模块可导入)
    from app.model_center import build_catalog

    files = {f["role"]: f for f in v43.SEEDVR2_3B["files"]}
    unet, vae = files["unet"], files["vae"]
    assert unet["size_bytes"] == 3_458_259_704 and vae["size_bytes"] == 501_324_814
    assert unet["sha256_prefix"] == "c3dec8bc" and unet["sha256_suffix"] == "a157"
    assert vae["sha256_prefix"] == "20678548" and vae["sha256_suffix"] == "2ca1"
    assert unet["sha256_display"] == "c3dec8bc…a157" and vae["sha256_display"] == "20678548…2ca1"
    assert unet["hash_status"] == "prefix_only_full_pending" and vae["hash_status"] == "prefix_only_full_pending"
    for f in (unet, vae):
        # 2026-12-30 真机：带 split_files/ 前缀的旧路径 404 → 正确路径不带 split_files/
        assert "split_files" not in f["download_path"] and "split_files" not in f["download_url"]
        assert f["download_path"].startswith("Comfy-Org/SeedVR2/resolve/main/")
    assert unet["download_path"].endswith("diffusion_models/seedvr2_3b_int8_convrot.safetensors")
    assert vae["download_path"].endswith("vae/seedvr2_ema_vae_fp16.safetensors")
    assert v43.SEEDVR2_3B["download_status"] == "verified_real_device"
    # 2026-12-31 #241 放大效果已真机验证 → 整体转正 verified_real_device
    assert v43.SEEDVR2_3B["status"] == "verified_real_device"

    rife = v43.RIFE_V4_26
    assert rife["size_bytes"] == 24_636_301 and rife["size_mb"] == 24.6
    assert rife["sha256"] == "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"
    assert rife["checksum_verified_real_device"] is True and rife["download_status"] == "verified_real_device"
    assert rife["status"] == "verified_real_device"

    # verify_rife_file 同时比对字节数与 SHA-256
    f = tmp_path / "rife4.26.pkl"
    f.write_bytes(b"not-the-real-rife-file")
    res = v43.verify_rife_file(f)
    assert res["match"] is False and res["size_match"] is False and res["ok"] is False and res["unverified"] is True
    big = tmp_path / "rife_sparse.pkl"
    with big.open("wb") as fh:
        fh.truncate(24_636_301)
    res2 = v43.verify_rife_file(big)
    assert res2["size_bytes"] == 24_636_301 and res2["size_match"] is True
    assert res2["match"] is False and res2["ok"] is False

    # 模型中心清单：SeedVR2 3B 主模 + VAE 的下载路径也不带 split_files/
    cat = {i["key"]: i for i in build_catalog(cfg)}
    for key, size_b, tail in (
        ("seedvr2_3b_int8", 3_458_259_704, "Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors"),
        ("seedvr2_3b_vae", 501_324_814, "Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors"),
    ):
        it = cat[key]
        assert it["size_bytes"] == size_b
        assert it["mirror_url"] == f"{cfg.hf_endpoint}/{tail}"
        assert "split_files" not in it["mirror_url"]
        assert it["download_status"] == "verified_real_device" and "split_files/" in it["note"]
    assert cat["seedvr2_3b_int8"]["target_folder"] == "diffusion_models"
    assert cat["seedvr2_3b_vae"]["target_folder"] == "vae"

    # verify_seedvr2_file：前缀/后缀 + 精确字节校验（完整哈希待补核）
    miss = v43.verify_seedvr2_file(tmp_path / "nope.safetensors", "unet")
    assert miss["ok"] is False and miss["size_match"] is False and miss["hash_status"] == "prefix_only_full_pending"
    fake = tmp_path / "fake_vae.safetensors"
    fake.write_bytes(b"x" * 10)
    r = v43.verify_seedvr2_file(fake, "vae")
    assert r["ok"] is False and r["size_match"] is False and r["prefix_match"] is False and r["role"] == "vae"
    with pytest.raises(ValueError):
        v43.verify_seedvr2_file(fake, "nope")


def test_qwen_and_kokoro_real_device_verified_1231():
    q = v43.QWEN_IMAGE_EDIT_2511
    assert q["status"] == "verified_real_device"
    assert q["real_device"]["outcome"] == "success" and q["real_device"]["date"] == "2026-12-31"
    assert "313.74" in q["verified_note"] and "7.6GB" in q["verified_note"]
    assert q["params"]["verified_low_vram"] is True
    assert any("WanGP" in g for g in q["gotchas"])

    k = v43.KOKORO_V1_1_ZH
    assert k["status"] == "verified_real_device"
    assert k["installed"] is True and k["tested"] is True
    assert k["install"]["venv"] == "E:\\muse\\kokoro-venv" and k["install"]["python"] == "3.11"
    assert k["install"]["packages"]["kokoro"] == "0.9.4" and k["install"]["packages"]["jieba"] == "0.42.1"
    assert k["install"]["jieba_size_bytes"] == 19214172
    assert k["install"]["model_size_mb"] == 312.1
    kr = k["real_device"]
    assert kr["date"] == "2026-12-31" and kr["voice"] == "zf_001"
    assert kr["duration_s"] == 4.9 and kr["output_bytes"] == 235244 and kr["elapsed_s"] == 29.5
    assert kr["output"].endswith("kokoro_sample_20261231.wav")


def test_seedvr2_and_rife_real_device_verified_1231():
    # 2026-12-31 #241：SeedVR2 3B 2× 放大与 RIFE v4.26 24→48fps 补帧真机转正
    s = v43.SEEDVR2_3B
    assert s["status"] == "verified_real_device"
    assert "unverified_note" not in s and "verified_note" in s
    warn = s["runtime_warning"]
    assert "3.1s/帧" in warn and "5876 MiB" in warn and "WanGP" in warn and "游戏" in warn
    sd = s["real_device"]
    assert sd["date"] == "2026-12-31" and sd["outcome"] == "success"
    assert sd["resolution_in"] == "832x480" and sd["resolution_out"] == "1664x960" and sd["scale_multiplier"] == 2
    assert sd["steps"] == 1 and sd["cfg"] == 1.0 and sd["sampler"] == "euler" and sd["scheduler"] == "simple"
    assert sd["denoise"] == 1.0 and sd["seed"] == 42 and sd["low_vram"] is True
    assert sd["models"] == ["seedvr2_3b_int8_convrot", "seedvr2_ema_vae_fp16"]
    assert sd["cold_run_s"] == 12.1 and sd["steady_s_per_frame"] == 3.1
    assert sd["frames_est"] == 107 and sd["est_107_frames_min"] == 5.5
    assert sd["vram_peak_mib"] == 5876
    assert sd["output"].endswith("seedvr2_test_2x.png") and sd["output_bytes"] == 2280908
    assert "红边" in sd["finding"] and "绘画笔触" in sd["finding"]
    assert any("红边" in g for g in s["gotchas"]) and any("WanGP" in g for g in s["gotchas"])
    assert s["params"]["verified_low_vram"] is True

    r = v43.RIFE_V4_26
    assert r["status"] == "verified_real_device"
    assert "unverified_note" not in r and "verified_note" in r
    dep = r["deploy"]
    assert dep["node_pack"] == "ComfyUI-Frame-Interpolation"
    assert "__init__.py.orig" in dep["node_pack_note"] and "未新装" in dep["node_pack_note"]
    assert dep["checkpoint"] == "ckpts/rife/rife426.pth"
    assert "198→158" in dep["checkpoint_note"] and "原文件未动" in dep["checkpoint_note"]
    rd = r["real_device"]
    assert rd["date"] == "2026-12-31" and rd["outcome"] == "success"
    assert rd["params"] == {"multiplier": 2, "fast_mode": True, "ensemble": True, "scale": 1.0, "dtype": "float32"}
    assert rd["output_fps"] == 48 and rd["output_frames"] == 213 and rd["output_resolution"] == "832x480"
    assert rd["output"].endswith("rife_test_48fps.mp4") and rd["output_bytes"] == 2183351
    assert rd["elapsed_s"] == 12.2 and rd["vram_peak_mib"] == 2036
    assert "拖影" in rd["finding"]

    # 全仓库仅剩 Qwen3-TTS 仍诚实 pending_real_device_test
    t = v43.QWEN3_TTS_17B_CUSTOMVOICE
    assert t["status"] == "pending_real_device_test"
    assert "Kokoro" in t["unverified_note"] and "不阻塞" in t["unverified_note"]


def test_ascii_cache_env_strengthened(cfg, tmp_path):
    from app.config import CACHE_ENV_KEYS, ascii_cache_path, non_ascii_cache_vars
    from installer import install_core

    assert ascii_cache_path("E:\\低显存AI工作台\\缓存", "cache") == "E:\\lowvram-studio\\cache"
    assert ascii_cache_path("", "cache").isascii() and "lowvram-studio" in ascii_cache_path("", "cache")
    assert ascii_cache_path("/tmp/中文用户/缓存", "triton").isascii()
    assert ascii_cache_path("/tmp/中文用户/缓存", "triton").endswith("lowvram-studio/triton")

    cfg.set("paths.cache_root", str(tmp_path / "中文缓存"))
    cfg.set("paths.temp_dir", str(tmp_path / "中文临时"))
    env = cfg.subprocess_env(base={"PATH": "/usr/bin", "TRITON_CACHE_DIR": "E:\\中文\\triton"})
    assert non_ascii_cache_vars(env) == []
    for k in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TEMP", "TMP"):
        assert k in env and env[k].isascii(), (k, env.get(k))
    assert env["TORCH_EXTENSIONS_DIR"].endswith("torch_extensions")
    assert env["CUDA_CACHE_PATH"].endswith("cuda")
    assert env["PATH"] == "/usr/bin"
    mapping = cfg.cache_env_mapping()
    assert set(CACHE_ENV_KEYS) <= set(mapping) and non_ascii_cache_vars(mapping) == []
    assert non_ascii_cache_vars({"TRITON_CACHE_DIR": "E:\\中文\\triton"}) == ["TRITON_CACHE_DIR"]

    launch = (ROOT / "启动_低显存AI工作台.bat").read_text(encoding="utf-8")
    assert "TORCH_EXTENSIONS_DIR=%CACHE%\\torch_extensions" in launch
    assert "CUDA_CACHE_PATH=%CACHE%\\cuda" in launch
    assert "SSH 会话编码" in launch and "WanGP 崩溃" in launch and "triton-cache" in launch

    env_map = install_core.build_env_map("E:\\低显存AI工作台")
    assert env_map["TORCH_EXTENSIONS_DIR"] == "E:\\lowvram-studio\\cache\\torch_extensions"
    assert env_map["CUDA_CACHE_PATH"] == "E:\\lowvram-studio\\cache\\cuda"
    assert non_ascii_cache_vars(env_map) == []

    import inspect
    from app import doctor

    assert "cache_env_ascii" in inspect.getsource(doctor.run_checks)


def test_wangp_lora_subdir_activated_loras_and_locked_steps(cfg, tmp_path):
    from app.wangp_client import (
        FASTH3_OMNI_FIXED_STEPS,
        build_settings,
        loras_multipliers_string,
        normalize_wangp_loras,
        resolve_wangp_lora_dir,
        wangp_lora_subdir,
    )

    assert FASTH3_OMNI_FIXED_STEPS == 8
    assert wangp_lora_subdir("minimax_h3_fasth3_omni") == "minimax_h3"
    assert wangp_lora_subdir("minimax_h3_fl2va_pruned") == "minimax_h3"
    assert wangp_lora_subdir("minimax_h3_ref2va_pruned") == "minimax_h3"
    assert wangp_lora_subdir("some_image_model") == ""
    root = tmp_path / "models" / "loras"
    cfg.set("paths.models_root", str(tmp_path / "models"))
    cfg.set("paths.loras_dir", "")
    assert resolve_wangp_lora_dir(cfg, "minimax_h3_fasth3_omni") == root / "minimax_h3"
    assert resolve_wangp_lora_dir(cfg, "minimax_h3_fl2va_pruned") == root / "minimax_h3"
    assert resolve_wangp_lora_dir(cfg, "other") == root
    cfg.set("paths.loras_dir", str(tmp_path / "my_loras"))
    assert resolve_wangp_lora_dir(cfg, "minimax_h3_fasth3_omni") == tmp_path / "my_loras" / "minimax_h3"

    assert normalize_wangp_loras([{"name": "loras\\minimax_h3\\bunny.safetensors"}]) == [{"name": "bunny.safetensors", "strength": 0.6}]
    assert normalize_wangp_loras(["loras/minimax_h3/Combat.safetensors", {"name": "x.safetensors", "strength": 0.35}]) == [
        {"name": "Combat.safetensors", "strength": 0.6},
        {"name": "x.safetensors", "strength": 0.35},
    ]
    assert loras_multipliers_string([{"name": "a", "strength": 0.6}, {"name": "b", "strength": 0.35}]) == "0.6 0.35"

    # 字段名必须是 activated_loras（不是 loras）+ loras_multipliers
    s = build_settings(
        "p",
        model_type="minimax_h3_fasth3_omni",
        steps=16,
        loras=[{"name": "loras/minimax_h3/BUNNY_Pure_2D_Anime.safetensors"}, "Combat.safetensors", {"name": "x.safetensors", "strength": 0.35}],
    )
    assert s["num_inference_steps"] == 8  # 步数写死 8（传 16 也没用）
    assert "loras" not in s
    assert s["activated_loras"] == ["BUNNY_Pure_2D_Anime.safetensors", "Combat.safetensors", "x.safetensors"]
    assert s["loras_multipliers"] == "0.6 0.6 0.35"

    # 非 omni 模型步数照常；不传 LoRA 时不写 activated_loras
    s2 = build_settings("p", model_type="minimax_h3_fl2va_pruned", steps=16)
    assert s2["num_inference_steps"] == 16 and "activated_loras" not in s2 and "loras" not in s2

    # extra 里误写 loras → 自动改写成 activated_loras，绝不把 loras 写进 settings
    s3 = build_settings("p", model_type="minimax_h3_fl2va_pruned", extra={"loras": ["Combat.safetensors"]})
    assert "loras" not in s3 and s3["activated_loras"] == ["Combat.safetensors"] and s3["loras_multipliers"] == "0.6"


class _FakeVideoWangP:
    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def client(self):
        return self

    async def run(self, settings, out_dir, **kw):
        from app.wangp_client import WanGPResult

        self.calls.append({"settings": dict(settings), "kw": kw})
        p = Path(out_dir) / "video_0001.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKEVIDEO")
        return WanGPResult(True, 0, output_files=[str(p)], duration_s=0.01, log_lines=["Video saved"])


class _FakeComfyForVideo:
    def __init__(self):
        self.freed = 0

    async def is_alive(self):
        return True

    async def ensure_ready(self):
        return None

    async def free(self):
        self.freed += 1

    async def stop_if_owned(self):
        return False


async def test_video_job_locks_omni_steps_and_passes_activated_loras(cfg):
    import asyncio
    import time as _time

    from app.gallery import GalleryStore
    from app.gpu_mutex import GpuMutex
    from app.jobs import JobManager
    from app.preferences import PreferenceStore
    from app.vram import GpuMonitor

    def _no_gpu_runner(cmd, **kw):
        raise FileNotFoundError()

    wangp = _FakeVideoWangP()
    comfy = _FakeComfyForVideo()
    jm = JobManager(cfg, comfy, wangp, GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), GpuMonitor(runner=_no_gpu_runner))
    job = jm.submit_video(
        {
            "prompt": "a cat runs",
            "mode": "t2v",
            "model_type": "minimax_h3_fasth3_omni",
            "resolution": "832x480",
            "frames": 81,
            "steps": 16,
            "seed": 1,
            "profile": "4",
            "loras": [{"name": "BUNNY_Pure_2D_Anime.safetensors"}, "loras/minimax_h3/Combat.safetensors"],
        }
    )
    t0 = _time.time()
    while job.status in ("queued", "running", "retrying") and _time.time() - t0 < 8:
        await asyncio.sleep(0.02)
    assert job.status == "done", job.error
    s = wangp.calls[0]["settings"]
    assert s["num_inference_steps"] == 8
    assert "loras" not in s
    assert s["activated_loras"] == ["BUNNY_Pure_2D_Anime.safetensors", "Combat.safetensors"]
    assert s["loras_multipliers"] == "0.6 0.6"
    assert job.params["steps_locked"] is True and job.params["steps_requested"] == 16
    assert job.params["activated_loras"][0] == {"name": "BUNNY_Pure_2D_Anime.safetensors", "strength": 0.6}
    assert any("写死 8 步" in c for c in job.changes)
    assert any("activated_loras" in c for c in job.changes)
    rec = job.result["record"]
    assert rec["steps_locked"] is True
    assert rec["activated_loras"] == [
        {"name": "BUNNY_Pure_2D_Anime.safetensors", "strength": 0.6},
        {"name": "Combat.safetensors", "strength": 0.6},
    ]
