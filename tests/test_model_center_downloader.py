import hashlib
import io
import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from app.downloader import (
    PickleBlockedError,
    auth_headers,
    check_space,
    download_with_resume,
    is_hf_mirror,
    is_pickle_risky,
    pickle_warning,
    target_folder,
)
from app.model_center import (
    ModelCenter,
    build_catalog,
    normalize_civitai_model,
    normalize_hf_model,
    rate_for_8gb,
)


def test_pickle_risk_detection():
    assert is_pickle_risky("model.ckpt")
    assert is_pickle_risky("MODEL.PT")
    assert is_pickle_risky("x.pth")
    assert is_pickle_risky("x.pkl")
    assert is_pickle_risky("pytorch_model.bin")
    assert not is_pickle_risky("model.safetensors")
    assert not is_pickle_risky("q4_k_m.gguf")
    w = pickle_warning("bad.ckpt")
    assert "⚠️" in w and "二次确认" in w


def test_auth_headers_never_send_hf_token_to_mirror():
    h = auth_headers("https://hf-mirror.com/black-forest-labs/FLUX.2-klein-4B/resolve/main/x.safetensors", hf_token="test-hf-token-123456")
    assert "Authorization" not in h
    h2 = auth_headers("https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/main/x.safetensors", hf_token="test-hf-token-123456")
    assert h2["Authorization"] == "Bearer test-hf-token-123456"
    h3 = auth_headers("https://civitai.com/api/download/models/1", civitai_api_key="civ-key-123456")
    assert h3["Authorization"] == "Bearer civ-key-123456"
    h4 = auth_headers("https://evil-mirror.example.com/x", hf_token="hf_X", civitai_api_key="civ-X")
    assert "Authorization" not in h4
    assert is_hf_mirror("https://hf-mirror.com/abc") and not is_hf_mirror("https://huggingface.co/abc")


def test_target_folder_mapping(tmp_path):
    assert target_folder(tmp_path, "checkpoint", "a.safetensors").name == "checkpoints"
    assert target_folder(tmp_path, "lora", "a.safetensors").name == "loras"
    assert target_folder(tmp_path, "LORA", "a.safetensors").name == "loras"
    assert target_folder(tmp_path, "upscale", "a.pth").name == "upscale_models"
    assert target_folder(tmp_path, "unet", "a.safetensors").name == "diffusion_models"
    assert target_folder(tmp_path, "clip", "a.safetensors").name == "text_encoders"
    assert target_folder(tmp_path, "vae", "a.safetensors").name == "vae"


def test_check_space(tmp_path):
    ok = check_space(tmp_path, 1024, margin=0)
    assert ok["ok"] is True
    bad = check_space(tmp_path, 10**15, margin=0)
    assert bad["ok"] is False and "空间不足" in bad["message"]


def test_rate_for_8gb():
    r = rate_for_8gb(size_bytes=4_000_000_000, filename="flux-2-klein-4b-fp8.safetensors")
    assert r["level"] == "recommended"
    r2 = rate_for_8gb(size_bytes=20_000_000_000, filename="huge.safetensors")
    assert r2["level"] == "too_big" and "不适合" in r2["label"]
    r3 = rate_for_8gb(size_bytes=8_500_000_000, filename="model.safetensors")
    assert r3["level"] == "caution"
    r4 = rate_for_8gb(size_bytes=64_000_000, filename="4x-UltraSharp.pth")
    assert "pickle" in r4["label"]
    r5 = rate_for_8gb(size_bytes=6_900_000_000, filename="sd_xl_base_1.0.safetensors", base_model="SDXL")
    assert r5["level"] == "recommended"


def test_catalog_lists_licenses_and_no_vram_mismatch(cfg):
    items = build_catalog(cfg)
    names = {i["key"]: i for i in items}
    assert "flux2_klein_4b_unet" in names and "realesrgan_x4plus" in names and "minimax_h3" in names
    assert "Apache-2.0" in names["flux2_klein_4b_unet"]["license"]
    assert "BSD-3-Clause" in names["realesrgan_x4plus"]["license"]
    assert "CC BY-NC-SA" in names["4x_ultrasharp"]["license"]
    assert "q4" not in names["flux2_klein_4b_unet"]["mirror_url"].lower()
    assert names["flux2_klein_4b_unet"]["mirror_url"].startswith(cfg.hf_endpoint)
    assert names["minimax_h3"]["mirror_url"] == ""  # 不代下 WanGP 管理的大模型


def test_normalizers():
    hf = normalize_hf_model({"id": "black-forest-labs/FLUX.2-klein-4B", "downloads": 123, "likes": 4, "tags": ["diffusion"]})
    assert hf["source"] == "hf" and hf["name"] == "FLUX.2-klein-4B"
    civ = normalize_civitai_model(
        {
            "id": 1,
            "name": "Anime XL",
            "type": "LORA",
            "creator": {"username": "someone"},
            "stats": {"downloadCount": 10, "thumbsUpCount": 2},
            "modelVersions": [{"name": "v1", "baseModel": "SDXL 1.0", "files": [{"name": "anime.safetensors", "sizeKB": 1024 * 100, "type": "Model", "downloadUrl": "https://civitai.com/x", "hashes": {"SHA256": "abc"}, "pickleScanResult": "Success"}]}],
        }
    )
    assert civ["base_model"] == "SDXL 1.0" and civ["files"][0]["sha256"] == "abc"
    assert civ["rating"]["level"] in ("recommended", "caution")


# ---------------- 断点续传 + SHA256 ----------------
DATA = b"0123456789abcdef" * 4096  # 64KB
SHA = hashlib.sha256(DATA).hexdigest()


def test_download_resume_with_range(tmp_path):
    part = tmp_path / "model.safetensors.part"
    part.write_bytes(DATA[:20000])
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(DATA)), "accept-ranges": "bytes"})
        seen["range"] = request.headers.get("range")
        if request.headers.get("range") == "bytes=20000-":
            body = DATA[20000:]
            return httpx.Response(206, content=body, headers={"content-range": f"bytes 20000-{len(DATA)-1}/{len(DATA)}", "content-length": str(len(body))})
        return httpx.Response(200, content=DATA)

    cli = httpx.Client(transport=httpx.MockTransport(handler))
    progress = []
    res = download_with_resume("https://hf-mirror.com/x/model.safetensors", tmp_path / "model.safetensors", client=cli, expected_sha256=SHA, on_progress=lambda a, b: progress.append((a, b)))
    assert res["ok"] is True, res
    assert seen["range"] == "bytes=20000-"
    assert (tmp_path / "model.safetensors").read_bytes() == DATA
    assert res["sha256"] == SHA
    assert progress and progress[-1][0] == len(DATA)
    # 已存在且 SHA 一致：跳过，不覆盖
    res2 = download_with_resume("https://hf-mirror.com/x/model.safetensors", tmp_path / "model.safetensors", client=cli, expected_sha256=SHA)
    assert res2["ok"] is True and res2.get("skipped") is True


def test_download_sha_mismatch(tmp_path):
    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(DATA)), "accept-ranges": "bytes"})
        return httpx.Response(200, content=DATA)

    cli = httpx.Client(transport=httpx.MockTransport(handler))
    res = download_with_resume("https://hf-mirror.com/x/m.safetensors", tmp_path / "m.safetensors", client=cli, expected_sha256="0" * 64)
    assert res["ok"] is False and res["error"] == "sha256_mismatch"
    assert not (tmp_path / "m.safetensors").exists()
    assert (tmp_path / "m.safetensors.part.bad").exists()


def test_download_does_not_overwrite_existing(tmp_path):
    (tmp_path / "m.safetensors").write_bytes(b"existing")
    cli = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"new")))
    res = download_with_resume("https://hf-mirror.com/x/m.safetensors", tmp_path / "m.safetensors", client=cli)
    assert res["ok"] is False and res["error"] == "already_exists"
    assert (tmp_path / "m.safetensors").read_bytes() == b"existing"


def test_download_cancel_keeps_part(tmp_path):
    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(DATA)), "accept-ranges": "bytes"})
        return httpx.Response(200, content=DATA)

    cli = httpx.Client(transport=httpx.MockTransport(handler))
    res = download_with_resume("https://hf-mirror.com/x/c.safetensors", tmp_path / "c.safetensors", client=cli, cancel_check=lambda: True)
    assert res["ok"] is False and res["error"] == "cancelled"


# ---------------- 搜索（MockTransport） ----------------
def test_search_hf_and_civitai(cfg):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            assert request.headers.get("authorization") is None  # 镜像不发送 token
            return httpx.Response(200, json=[{"id": "black-forest-labs/FLUX.2-klein-4B", "downloads": 100, "likes": 5, "tags": ["diffusion"]}])
        if request.url.path == "/api/models/black-forest-labs/FLUX.2-klein-4B":
            return httpx.Response(200, json={"siblings": [{"rfilename": "flux-2-klein-4b-fp8.safetensors", "size": 4_000_000_000}, {"rfilename": "model.ckpt", "size": 1000}]})
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, json={"items": [{"id": 5, "name": "Anime LoRA", "type": "LORA", "creator": {"username": "u"}, "stats": {"downloadCount": 1, "thumbsUpCount": 1}, "modelVersions": [{"name": "v1", "baseModel": "SDXL 1.0", "files": [{"name": "anime.safetensors", "sizeKB": 100000, "downloadUrl": "https://civitai.com/api/download/models/9", "hashes": {"SHA256": "abc"}}]}]}]})
        return httpx.Response(404)

    cfg.set("network.hf_token", "test-hf-token-654321")
    cfg.set("network.civitai_api_key", "civ-secret-key")
    mc = ModelCenter(cfg, client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    items = mc.search_hf("flux klein")
    assert items[0]["id"] == "black-forest-labs/FLUX.2-klein-4B"
    files = mc.hf_model_files("black-forest-labs/FLUX.2-klein-4B")
    assert files[0]["download_url"].startswith("https://hf-mirror.com/")
    assert files[0]["rating"]["level"] == "recommended"
    assert files[1]["risky"] is True
    civ = mc.search_civitai("anime")
    assert civ[0]["type"] == "LORA" and civ[0]["rating"]["level"] in ("recommended", "caution")


def test_start_download_blocks_pickle(cfg, tmp_path):
    mc = ModelCenter(cfg)
    with pytest.raises(PickleBlockedError) as exc:
        mc.start_download(url="https://hf-mirror.com/x/bad.ckpt", filename="bad.ckpt", model_type="checkpoint", allow_risky=False)
    assert "⚠️" in str(exc.value) and "二次确认" in str(exc.value)
    # 不存在的文件类型：太大 → 空间检查拦截（不真正下载）
    big = tmp_path / "big.safetensors"
    with pytest.raises(RuntimeError) as exc2:
        mc.start_download(url="https://hf-mirror.com/x/big.safetensors", filename="big.safetensors", model_type="checkpoint", size_bytes=10**16)
    assert "空间不足" in str(exc2.value)


def test_start_download_success_thread(cfg, monkeypatch):
    import app.model_center as mc_mod

    monkeypatch.setattr(mc_mod, "check_space", lambda target_dir, needed_bytes, margin=0: {"ok": True, "free_bytes": 10**12, "need_bytes": int(needed_bytes), "message": "ok"})
    payload = b"SAFETENSORS" * 100

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(payload)), "accept-ranges": "bytes"})
        return httpx.Response(200, content=payload)

    mc = ModelCenter(cfg, client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    t = mc.start_download(url="https://hf-mirror.com/x/ok.safetensors", filename="ok.safetensors", model_type="lora", expected_sha256=hashlib.sha256(payload).hexdigest(), size_bytes=len(payload))
    for _ in range(100):
        d = [x for x in mc.list_downloads() if x["id"] == t["id"]][0]
        if d["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert d["status"] == "done", d
    assert (cfg.get("paths.models_root") + "/loras/ok.safetensors").replace("/", "\\") in d["path"].replace("/", "\\")
    assert Path(d["path"]).read_bytes() == payload
