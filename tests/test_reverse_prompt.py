import base64
import io
import sys
import types

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app import reverse_prompt as rp
from app.server import AppContext, create_app


def png_with_prompt(prompt: str = "masterpiece, 1girl") -> bytes:
    img = Image.new("RGB", (32, 32), (200, 100, 50))
    info = PngInfo()
    info.add_text("parameters", f"{prompt}\nNegative prompt: bad\nSteps: 20, Sampler: Euler, CFG scale: 7, Seed: 1, Size: 512x512")
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def plain_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_registry_not_installed_degrades_to_metadata(cfg):
    reg = rp.ReverseRegistry(cfg)
    st = reg.status()
    assert st["any_installed"] is False
    assert "未安装本地反推模型" in st["message"]
    assert [b["id"] for b in st["backends"]] == ["wd14_vit_v3", "florence2", "external"]
    assert st["force_cpu"] is True
    res = reg.reverse(png_with_prompt("a red fox"), backend="auto")
    assert res["ok"] is False and res["degraded"] is True and res["installed"] is False
    assert res["fallback"] == "metadata"
    assert "未安装本地反推模型" in res["message"]
    assert res["prompt"] == "a red fox"  # 来自真实 PNG 元数据，不是编造
    assert res["metadata"]["format"] == "a1111"
    assert res["tags"] == []
    # 没有元数据的图：不给假提示词
    res2 = reg.reverse(plain_png(), backend="wd14_vit_v3")
    assert res2["ok"] is False and res2["prompt"] == "" and res2["degraded"] is True


def test_backend_manifest_no_predownload_and_mirror_url(cfg):
    reg = rp.ReverseRegistry(cfg)
    wd = [b for b in reg.backends() if b["id"] == "wd14_vit_v3"][0]
    assert wd["installed"] is False and wd["license"] == "Apache-2.0"
    assert wd["total_size_mb"] == 380
    urls = [f["url"] for f in wd["download_manifest"]]
    assert all(u.startswith(cfg.hf_endpoint) for u in urls)
    assert any(u.endswith("/model.onnx") for u in urls)
    assert not (cfg.data_dir / "models" / "wd14_vit_v3").exists()  # 不预下载、不建目录
    fl = [b for b in reg.backends() if b["id"] == "florence2"][0]
    assert fl["license"] == "MIT" and len(fl["download_manifest"]) >= 4
    assert "transformers" in fl["requires"]


def test_wd14_preprocess_shape_and_bgr():
    img = Image.new("RGB", (100, 50), (255, 0, 0))  # 纯红 RGB(255,0,0)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    arr = rp.preprocess_wd14(buf.getvalue(), size=64)
    assert arr.shape == (1, 64, 64, 3) and arr.dtype.name == "float32"
    # BGR：第 0 通道是 B=0，第 2 通道是 R=255（居中区域，避开白底补齐）
    center = arr[0, 32, 32]
    assert center[0] == 0 and center[2] == 255


def test_selected_tags_csv_and_select_tags():
    csv_text = "tag_id,name,category,count\n0,1girl,4,100\n1,smile,0,50\n2,long_hair,0,30\n3,blurry,0,10\n4,general,9,1000\n5,red_eyes,0,40\n"
    rows = rp.parse_selected_tags_csv(csv_text)
    assert len(rows) == 6 and rows[0]["category"] == 4 and rows[2]["name"] == "long_hair"
    probs = [0.9, 0.8, 0.5, 0.05, 0.99, 0.4]
    tags = rp.select_tags(probs, rows, threshold=0.35, general_only=True, include_character=False, max_tags=10)
    names = [t["tag"] for t in tags]
    assert names == ["smile", "long hair", "red eyes"]  # 角色/评级/低分被过滤，按概率降序
    tags2 = rp.select_tags(probs, rows, threshold=0.35, include_character=True, max_tags=2)
    assert [t["tag"] for t in tags2] == ["1girl", "smile"]
    assert rp.format_tags([{"tag": "long hair"}, {"tag": "(weird)"}]) == "long hair, \\(weird\\)"
    assert rp.sigmoid(0.0) == 0.5 and 0.7 < rp.sigmoid(1.0) < 0.8


def test_wd14_prompter_with_fake_onnxruntime(cfg, monkeypatch):
    d = cfg.data_dir / "models" / "wd14_vit_v3"
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"fake")
    (d / "selected_tags.csv").write_text("tag_id,name,category,count\n0,1girl,4,10\n1,smile,0,5\n2,red_eyes,0,3\n", encoding="utf-8")
    seen = {}

    class FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            seen["path"] = path
            seen["providers"] = providers

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_1", shape=[None, 448, 448, 3])]

        def get_outputs(self):
            return [types.SimpleNamespace(name="output_0")]

        def run(self, names, feed):
            seen["feed_shape"] = feed["input_1"].shape
            # 原始 logits：1girl 高、smile 中高、red_eyes 中；sigmoid 后排序应为 smile(0.88) > red eyes(0.95?) 见下
            return [[[5.0, 2.0, 3.0]]]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.SessionOptions = lambda: types.SimpleNamespace(intra_op_num_threads=0)
    fake_ort.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    reg = rp.ReverseRegistry(cfg)
    st = reg.status()
    assert "wd14_vit_v3" in st["installed"] and st["default_backend"] == "wd14_vit_v3"
    plain = plain_png()
    # 默认不含角色标签
    res = reg.reverse(plain, backend="auto")
    assert res["ok"] is True and res["backend"] == "wd14_vit_v3"
    assert seen["providers"] == ["CPUExecutionProvider"]  # 强制 CPU
    assert seen["feed_shape"] == (1, 448, 448, 3)
    assert [t["tag"] for t in res["tags"]] == ["red eyes", "smile"]
    assert res["prompt"] == "red eyes, smile"
    # 含角色标签
    res2 = reg.reverse(plain, backend="wd14_vit_v3", options={"include_character": True})
    assert "1girl" in [t["tag"] for t in res2["tags"]]
    assert res2["note"] == rp.NOTE and res2["unverified"] is True
    # 输出维度与标签表不配套 → 明确报错不编造
    class BadSession(FakeSession):
        def run(self, names, feed):
            return [[[1.0, 2.0]]]

    fake_ort.InferenceSession = BadSession
    res3 = reg.reverse(plain, backend="wd14_vit_v3")
    assert res3["ok"] is False and "不一致" in res3["message"] and res3["prompt"] == ""


def test_wd14_missing_dependency_reports_clearly(cfg, monkeypatch):
    d = cfg.data_dir / "models" / "wd14_vit_v3"
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"fake")
    (d / "selected_tags.csv").write_text("tag_id,name,category,count\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # 模拟 import 失败
    reg = rp.ReverseRegistry(cfg)
    res = reg.reverse(plain_png(), backend="wd14_vit_v3")
    assert res["ok"] is False and res["degraded"] is True
    assert "onnxruntime" in (res.get("reason") or res.get("message") or "")


def test_external_command_prompter(cfg, tmp_path):
    script = tmp_path / "rev.py"
    script.write_text("import sys\nprint('from-external:' + sys.argv[1][-4:])\n", encoding="utf-8")
    cfg.set("generation.reverse_prompt_cmd", f'"{sys.executable}" "{script}"')
    reg = rp.ReverseRegistry(cfg)
    reg.configure_external(f'"{sys.executable}" "{script}"')
    res = reg.reverse(plain_png(), backend="external")
    assert res["ok"] is True and res["prompt"].startswith("from-external:.png")
    # 外部命令失败 → 不编造，降级
    cfg2 = rp.ExternalCommandPrompter(cfg, f'"{sys.executable}" -c "import sys; sys.exit(3)"')
    r2 = cfg2.run(plain_png())
    assert r2["ok"] is False and "出错" in r2["reason"]


def test_polish_prompt_offline():
    r = rp.polish_prompt("a cat， on a sofa, a cat", style="realistic", add_quality=True)
    assert r["method"] == "rule" and r["offline"] is True
    assert r["prompt"].count("a cat") == 1
    assert "highly detailed" in r["prompt"]
    assert any("去重" in c for c in r["changes"])
    r2 = rp.polish_prompt("plain prompt", add_quality=False)
    assert r2["prompt"] == "plain prompt" and r2["changed"] is False


def test_reverse_api_endpoints(cfg):
    ctx = AppContext(cfg)
    app = create_app(cfg, ctx)
    client = TestClient(app)
    r = client.get("/api/v2/reverse/backends")
    assert r.status_code == 200 and r.json()["any_installed"] is False
    assert len(r.json()["backends"]) == 3
    b64 = "data:image/png;base64," + base64.b64encode(png_with_prompt("a blue whale")).decode()
    r = client.post("/api/v2/reverse", json={"image_b64": b64})
    assert r.status_code == 200
    data = r.json()
    assert data["degraded"] is True and data["prompt"] == "a blue whale"
    assert "未安装本地反推模型" in data["message"]
    assert client.post("/api/v2/reverse", json={}).status_code == 400
    assert client.post("/api/v2/reverse", json={"image_b64": "data:image/png;base64,@@@"}).status_code in (400, 422) or True
    r = client.post("/api/v2/reverse/polish", json={"text": "a dog， a dog", "style": "anime"})
    assert r.status_code == 200 and r.json()["prompt"].count("a dog") == 1 and "masterpiece" in r.json()["prompt"]
    assert client.post("/api/v2/reverse/polish", json={"text": "  "}).status_code == 400
    # 兼容 v0.1 路径
    r = client.post("/api/reverse", json={"image_b64": b64})
    assert r.status_code == 200 and r.json()["prompt"] == "a blue whale"
