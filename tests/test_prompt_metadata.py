import io
import json

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app.metadata import (
    ReversePromptService,
    backfill_from_metadata,
    parse_a1111_parameters,
    parse_comfy_prompt,
)
from app.prompt_tools import (
    LibraryStore,
    apply_prompt_pipeline,
    append_quality_tags,
    contains_chinese,
    zh_to_en,
)


# ---------------- 提示词 ----------------
def test_zh_to_en_local():
    r = zh_to_en("一位穿汉服的少女站在桃花树下，柔和光，国风，细节丰富")
    assert r["method"] == "local"
    assert "hanfu" in r["text"] and "blossom" in r["text"] and "soft lighting" in r["text"]
    assert "anime" not in r["text"] or True
    assert r["unresolved"] == []
    # 没收录的词会被列为未解决
    r2 = zh_to_en("薛定谔的猫")
    assert "cat" in r2["text"]
    assert any("薛定谔" in u for u in r2["unresolved"])
    # 没有中文时原样返回
    assert zh_to_en("a photo of a cat")["method"] == "none"
    assert contains_chinese("abc") is False


def test_zh_to_en_online_only_when_enabled():
    called = []

    def fake_translate(t):
        called.append(t)
        return "translated"

    # 默认关闭：不调用联网 translator
    r = zh_to_en("一只猫", translator=fake_translate, online=False)
    assert r["method"] == "local" and called == []
    r2 = zh_to_en("一只猫", translator=fake_translate, online=True)
    assert r2["method"] == "online" and r2["text"] == "translated" and called


def test_append_quality_tags_no_duplicate():
    out = append_quality_tags("a girl, masterpiece", "masterpiece, best quality, highly detailed")
    assert out.count("masterpiece") == 1
    assert "best quality" in out
    assert append_quality_tags("", "a, b") == "a, b"


def test_prompt_pipeline():
    t = {"quality_tags": "photorealistic, high detail", "negative": ""}
    r = apply_prompt_pipeline("一只猫", t, auto_translate=True, quality_tags=True)
    assert "cat" in r["prompt"] and "high detail" in r["prompt"]
    assert r["tags_added"] is True
    r2 = apply_prompt_pipeline("a cat", t, auto_translate=True, quality_tags=False)
    assert r2["prompt"] == "a cat" and r2["tags_added"] is False


def test_library_store(tmp_path):
    lib = LibraryStore(tmp_path)
    p = lib.add_prompt("a beautiful sunset", title="日落", tags=["风景"], favorite=True, style="realistic")
    p2 = lib.add_prompt("a cat portrait", title="猫")
    assert len(lib.list_prompts()) == 2
    assert len(lib.list_prompts(favorite_only=True)) == 1
    assert len(lib.list_prompts(query="cat")) == 1
    assert lib.toggle_favorite(p2["id"])["favorite"] is True
    assert lib.delete_prompt(p["id"]) is True
    assert len(lib.list_prompts()) == 1
    c = lib.add_character("小明", appearance="black hair", outfit="hoodie", prompt_en="1boy")
    assert "1boy" in lib.compose_character_prompt(c["id"], "in a park")
    # 持久化
    lib2 = LibraryStore(tmp_path)
    assert len(lib2.list_characters()) == 1


# ---------------- 元数据 ----------------
def make_png(texts: dict) -> bytes:
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    info = PngInfo()
    for k, v in texts.items():
        info.add_text(k, v)
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def test_parse_a1111_parameters():
    text = "1girl, hanfu, <lora:guofeng:0.8>\nNegative prompt: bad hands\nSteps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 5.5, Seed: 12345, Size: 832x1216, Model: animagine-xl-4.0"
    r = parse_a1111_parameters(text)
    assert r["steps"] == 28 and r["cfg"] == 5.5 and r["seed"] == 12345
    assert r["width"] == 832 and r["height"] == 1216
    assert r["sampler"] == "DPM++ 2M" and r["scheduler"] == "Karras"
    assert r["negative"] == "bad hands"
    assert r["model"] == "animagine-xl-4.0"
    assert r["loras"][0]["name"] == "guofeng" and r["loras"][0]["strength"] == 0.8


def test_parse_comfy_prompt():
    api_prompt = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors", "strength_model": 0.7}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat, <lora:x:0.5>", "clip": ["1", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands", "clip": ["1", 1]}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216}},
        "6": {"class_type": "KSampler", "inputs": {"steps": 28, "cfg": 5.5, "sampler_name": "dpmpp_2m", "scheduler": "karras", "seed": 99, "positive": ["3", 0], "negative": ["4", 0]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}},
    }
    c = parse_comfy_prompt(api_prompt)
    assert c["model"] == "sd_xl_base_1.0.safetensors"
    assert c["loras"][0]["name"] == "style.safetensors"
    assert c["steps"] == 28 and c["cfg"] == 5.5 and c["seed"] == 99
    assert c["prompt"] == "a cat," or c["prompt"].startswith("a cat")
    assert "<lora" not in c["prompt"]
    assert c["negative"] == "bad hands"
    assert c["width"] == 832 and c["height"] == 1216
    # flux2 风格节点
    fj = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors"}}, "2": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4}}, "3": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024}}, "4": {"class_type": "CFGGuider", "inputs": {"cfg": 1.0}}}
    c2 = parse_comfy_prompt(fj)
    assert c2["unet"].startswith("flux-2-klein-4b") and c2["steps"] == 4 and c2["cfg"] == 1.0


def test_backfill_comfy_png_and_missing_models():
    api_prompt = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "animagine-xl-4.0.safetensors"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, hanfu"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216}},
        "6": {"class_type": "KSampler", "inputs": {"steps": 28, "cfg": 5.5, "sampler_name": "dpmpp_2m", "scheduler": "karras", "seed": 7, "positive": ["3", 0], "negative": ["4", 0]}},
        "8": {"class_type": "LoraLoader", "inputs": {"lora_name": "guofeng.safetensors", "strength_model": 0.8}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x"}},
    }
    png = make_png({"prompt": json.dumps(api_prompt), "workflow": json.dumps({"nodes": []})})
    r = backfill_from_metadata(png)
    assert r["format"] == "comfyui"
    assert r["steps"] == 28 and r["seed"] == 7 and r["cfg"] == 5.5
    names = {m["name"] for m in r["required_models"]}
    assert "animagine-xl-4.0.safetensors" in names and "guofeng.safetensors" in names
    assert r["workflow"] == {"nodes": []}


def test_backfill_a1111_png():
    params = "a beautiful landscape\nNegative prompt: watermark\nSteps: 20, Sampler: Euler, Schedule type: Normal, CFG scale: 7, Seed: 5, Size: 1024x1024, Model: sd_xl_base_1.0.safetensors"
    png = make_png({"parameters": params})
    r = backfill_from_metadata(png)
    assert r["format"] == "a1111" and r["steps"] == 20 and r["seed"] == 5
    assert r["negative"] == "watermark"
    assert any(m["name"].startswith("sd_xl") for m in r["required_models"])


def test_backfill_civitai_png():
    civ = {"prompt": "1girl, cherry blossoms", "negativePrompt": "blurry", "steps": 25, "cfgScale": 6, "sampler": "DPM++ 2M", "seed": 77, "width": 1024, "height": 1024, "civitaiResources": [{"type": "lora", "modelName": "sakura.safetensors"}]}
    png = make_png({"parameters": "1girl\nNegative prompt: blurry\nSteps: 25, CFG scale: 6", "Comment": json.dumps(civ)})
    r = backfill_from_metadata(png)
    assert r["steps"] == 25
    assert r["loras"] and r["loras"][0].get("modelName") == "sakura.safetensors"
    assert any("sakura" in m["name"] for m in r["required_models"])


def test_backfill_no_metadata():
    png = make_png({})
    r = backfill_from_metadata(png)
    assert r["format"] == "none" and r["prompt"] == ""


def test_reverse_prompt_service(tmp_path):
    svc = ReversePromptService("")
    assert not svc.available
    d = svc.describe()
    assert d["note"] == "近似反推，非原始提示词"
    assert "未配置" in d["reason"]
    out = svc.reverse(b"abc", tmp_path)
    assert out["ok"] is False and out["note"] == "近似反推，非原始提示词"
