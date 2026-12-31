import asyncio
import json
import struct
import time
from pathlib import Path

import pytest

from app import __version__, doctor, experimental
from app.config import Config, VERSION
from app.downloader import DownloadTask, preallocate_file, download_with_resume
from app.gpu_mutex import GpuMutex
from app.jobs import JobManager
from app.model_center import build_catalog, smoke_test_file
from app.preferences import PreferenceStore
from app.gallery import GalleryStore
from app.server import AppContext, create_app
from app.wangp_client import WanGPResult, build_cli_args, build_settings, clean_settings
from app import wangp_features as wf
from fastapi.testclient import TestClient


# ---------------- WanGP 参数升级 ----------------
def test_profile_cli_args_and_legacy_ladder():
    assert build_cli_args({}, profile="0") == ["--profile", "0"]
    assert build_cli_args({}, profile="4") == ["--profile", "4"]
    assert build_cli_args({}, profile="4+") == ["--profile", "4.5"]
    assert build_cli_args({}, profile="5", extra_args=["--attention", "sage2"]) == ["--profile", "5", "--attention", "sage2"]
    # 非法 profile 忽略，回到旧梯子
    a = build_cli_args({"_low_vram": True}, profile="9")
    assert "--profile" in a and "4.5" in a
    assert build_cli_args({}, profile=None, low_vram_level=2)[1] == "5"
    # 显式 profile 优先于 low_vram_level
    assert build_cli_args({}, low_vram_level=2, profile="4") == ["--profile", "4"]


def test_build_settings_ref_images_and_clean():
    ref = "/tmp/ref1.png"
    s = build_settings("p", model_type="minimax_h3_ref2va_pruned", ref_images=[ref], video_prompt_type="KI", low_vram=True)
    assert s["image_refs"] == [str(Path(ref).resolve())] and s["video_prompt_type"] == "KI"
    assert "image_start" not in s
    s2 = build_settings("p", video_prompt_type="I")  # 没有 ref_images 时也允许透传 video_prompt_type
    assert s2["video_prompt_type"] == "I"
    sc = clean_settings(s)
    assert all(not k.startswith("_") for k in sc)


def test_parse_and_detect_wangp_version(tmp_path):
    assert wf.parse_wangp_version("## 27th of December 2026: WanGP v24.10 - Leftovers\n") == "24.10"
    assert wf.parse_wangp_version("WanGP v20.00 - VRAM and RAM") == "20.00"
    assert wf.parse_wangp_version("no version here") == ""
    d = tmp_path / "wangp"
    d.mkdir()
    (d / "README.md").write_text("# WanGP\n## 17th of November 2026: WanGP v20.00 - VRAM\n", encoding="utf-8")
    info = wf.detect_wangp_version(d)
    assert info["known"] is True and info["version"] == "20.00" and info["source"] == "README.md"
    assert wf.detect_wangp_version(tmp_path / "nope")["known"] is False
    assert wf.detect_wangp_version(None)["known"] is False
    empty = tmp_path / "empty"
    empty.mkdir()
    assert wf.detect_wangp_version(empty)["known"] is False
    assert wf.version_ge("20.00", "20.00") and wf.version_ge("24.10", "20.00") and not wf.version_ge("18.19", "20.00")
    assert not wf.version_ge("", "0.1") and not wf.version_ge(None, "1")


def test_feature_plan_version_gating_and_hints():
    # 旧版 v18.19：Smart Inputs Chunker / LiveVAE 降级，Profile 0 不可用 → 回退 4
    plan = wf.resolve_video_feature_plan({"profile": "0", "smart_inputs_chunker": "auto", "livevae_int8": True, "veda_sparse": True}, {"version": "18.19", "known": True})
    assert plan["profile"] == "4"
    assert any("v18.21" in d for d in plan["degraded"])
    assert any("Smart Inputs Chunker" in d and "v20.00" in d for d in plan["degraded"])
    assert any("LiveVAE" in d and "v24.10" in d for d in plan["degraded"])
    # Veda Sparse：v18.19 ≥ 18.00 → 启用并给建议卡（界面配置项，不是 CLI）
    assert "veda_sparse" in plan["enabled"]
    assert any(h["feature"] == "veda_sparse" and "Veda Sparse" in h["where"] for h in plan["hints"])
    assert "livevae_int8" not in plan["enabled"]
    # 新版 v24.10：全部启用
    plan2 = wf.resolve_video_feature_plan({"profile": "0", "smart_inputs_chunker": "auto", "livevae_int8": True, "extreme_chunker": True, "mmgp_v4": True, "draft_preview": True}, {"version": "24.10", "known": True})
    assert plan2["profile"] == "0" and plan2["degraded"] == []
    for fid in ("smart_inputs_chunker", "extreme_chunker", "livevae_int8", "mmgp_v4", "draft_preview"):
        assert fid in plan2["enabled"]
    assert any("Configuration > Performance > Smart Inputs Chunker" in h["where"] for h in plan2["hints"])
    # 版本未知：保守（不降级但标未验证/等本机实测）
    plan3 = wf.resolve_video_feature_plan({"smart_inputs_chunker": "auto", "profile": "0"}, {"version": "", "known": False})
    assert plan3["profile"] == "0" and plan3["version_known"] is False
    assert any("未验证" in h["note"] for h in plan3["hints"])
    # 显式关闭 Smart Inputs Chunker
    plan4 = wf.resolve_video_feature_plan({"smart_inputs_chunker": "off"}, {"version": "24.10", "known": True})
    assert "smart_inputs_chunker" not in plan4["enabled"]
    # low_vram 旧参数 → 4.5
    assert wf.resolve_video_feature_plan({"low_vram": True}, None)["profile"] == "4.5"


def test_draft_and_refine_params():
    base = {"resolution": "832x480", "width": 832, "height": 480, "frames": 124, "steps": 8}
    d = wf.draft_params(base)
    assert (d["resolution"], d["frames"], d["steps"], d["draft"]) == ("640x384", 81, 4, True)
    assert base["resolution"] == "832x480"  # 不改原 dict
    r = wf.refine_params(d)
    assert r["resolution"] == "1280x720" and r["steps"] == 8 and r["draft"] is False and r["refined_from_draft"] is True
    # 封顶 1280x720
    r2 = wf.refine_params({"width": 1024, "height": 1024, "frames": 81, "steps": 4})
    assert r2["resolution"] == "1280x720"
    r3 = wf.refine_params(d, target_resolution="960x540")
    assert r3["resolution"] == "960x540"


class FakeComfy:
    async def is_alive(self):
        return True

    async def ensure_ready(self):
        return None

    async def free(self):
        return None

    async def stop_if_owned(self):
        return False

    async def restart_with_reserve(self, g):
        return False


class RecordingWangPClient:
    def __init__(self, facade):
        self.facade = facade

    async def run(self, settings, out_dir, **kw):
        self.facade.calls.append({"settings": dict(settings), "kw": kw})
        if self.facade.oom_times > 0:
            self.facade.oom_times -= 1
            return WanGPResult(False, 1, oom=True, error="CUDA out of memory", log_lines=["CUDA out of memory"])
        p = Path(out_dir) / "video_0001.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKEVIDEO")
        return WanGPResult(True, 0, output_files=[str(p)], duration_s=0.01, log_lines=["Video saved"])


class RecordingWangP:
    def __init__(self):
        self.calls = []
        self.oom_times = 0

    def available(self):
        return True

    def client(self):
        return RecordingWangPClient(self)


def _no_gpu():
    from app.vram import GpuMonitor

    def runner(cmd, **kw):
        raise FileNotFoundError()

    return GpuMonitor(runner=runner)


def _jm(cfg):
    wangp = RecordingWangP()
    jm = JobManager(cfg, FakeComfy(), wangp, GpuMutex(), PreferenceStore(cfg.data_dir), GalleryStore(cfg.output_dir, cfg.data_dir), _no_gpu())
    return jm, wangp


async def _wait(jm, job, timeout=5.0):
    t0 = time.time()
    while job.status in ("queued", "running", "retrying") and time.time() - t0 < timeout:
        await asyncio.sleep(0.02)
    return job


async def test_video_job_profile_hints_and_oom_escalation(cfg, tmp_path):
    # 造一个 WanGP 目录 README，让版本检测走真实路径
    wp = tmp_path / "wangp"
    wp.mkdir()
    (wp / "README.md").write_text("WanGP v24.10 - Leftovers\n", encoding="utf-8")
    cfg.set("wangp.path", str(wp))
    jm, wangp = _jm(cfg)
    job = jm.submit_video({"prompt": "a cat runs", "mode": "t2v", "resolution": "640x384", "frames": 81, "steps": 4, "seed": 5, "profile": "4", "smart_inputs_chunker": "auto", "veda_sparse": True, "draft_preview": False})
    await _wait(jm, job)
    assert job.status == "done", job.error
    c0 = wangp.calls[0]
    assert c0["kw"]["profile"] == "4"
    assert c0["settings"]["resolution"] == "640x384" and "image_start" not in c0["settings"]
    # 建议卡进入 changes 与 record
    assert any("Smart Inputs Chunker" in c for c in job.changes) and any("Veda Sparse" in c for c in job.changes)
    rec = json.loads(Path(job.result["items"][0]["path"] + ".json").read_text(encoding="utf-8"))
    assert rec["feature_plan"]["profile"] == "4" and rec["feature_plan"]["wangp_version"] == "24.10"
    assert any(h["feature"] == "smart_inputs_chunker" for h in rec["feature_plan"]["hints"])
    # 爆显存：第 1 次重试升到 4.5（低显存档），第 2 次降分辨率仍 4.5，第 3 次最低显存档升到 5
    wangp.calls.clear()
    wangp.oom_times = 3
    job2 = jm.submit_video({"prompt": "a cat runs", "mode": "t2v", "resolution": "832x480", "frames": 124, "steps": 8, "seed": 6, "profile": "4"})
    await _wait(jm, job2)
    assert job2.status == "done", job2.error
    profiles = [c["kw"]["profile"] for c in wangp.calls]
    assert profiles == ["4", "4.5", "4.5", "5"]
    assert len(job2.attempts) == 4


async def test_video_job_draft_and_refine_and_unknown_version_degrades(cfg, tmp_path):
    wp = tmp_path / "wangp_old"
    wp.mkdir()
    (wp / "README.md").write_text("WanGP v18.19 - More Drama per Gigabyte\n", encoding="utf-8")
    cfg.set("wangp.path", str(wp))
    jm, wangp = _jm(cfg)
    job = jm.submit_video({"prompt": "a cat", "mode": "t2v", "resolution": "832x480", "frames": 124, "steps": 8, "seed": 1, "profile": "0", "draft_preview": True, "livevae_int8": True})
    await _wait(jm, job)
    assert job.status == "done", job.error
    s = wangp.calls[0]["settings"]
    assert s["resolution"] == "640x384" and s["video_length"] == 81 and s["num_inference_steps"] == 4
    assert any("Profile 0" in c for c in job.changes)
    assert any("LiveVAE" in c for c in job.changes)
    # refine_2x：回到正式档
    wangp.calls.clear()
    job2 = jm.submit_video({"prompt": "a cat", "mode": "t2v", "resolution": "640x384", "frames": 81, "steps": 4, "seed": 2, "refine_2x": True})
    await _wait(jm, job2)
    s2 = wangp.calls[0]["settings"]
    assert s2["resolution"] == "1280x720" and s2["num_inference_steps"] == 8


# ---------------- 实验性开关 ----------------
def test_experimental_defaults_off_and_api(cfg):
    ctx = AppContext(cfg)
    client = TestClient(create_app(cfg, ctx))
    r = client.get("/api/v2/experimental").json()
    ids = [x["id"] for x in r["items"]]
    assert ids == ["nunchaku_fp4", "cachedit", "sageattention2"]
    assert all(x["enabled"] is False for x in r["items"])
    assert all(x["risk"] in ("中", "高") and x["unverified"] is True for x in r["items"])
    r = client.post("/api/v2/experimental", json={"id": "cachedit", "enabled": True})
    assert r.status_code == 200 and r.json()["item"]["enabled"] is True
    assert cfg.get("experimental.cachedit") is True and cfg.get("experimental.nunchaku_fp4") is False
    assert client.post("/api/v2/experimental", json={"id": "nope", "enabled": True}).status_code == 400
    assert all(x["enabled"] is False for x in experimental.catalog(Config(config_path=cfg.path.parent / "fresh.json", work_root=str(cfg.path.parent / "w2"))))


# ---------------- Doctor 新检 ----------------
def test_parse_linux_disk_kind_and_detect(tmp_path):
    assert doctor.parse_linux_disk_kind("nvme0n1p3", "0") == "nvme"
    assert doctor.parse_linux_disk_kind("sda1", "1") == "hdd"
    assert doctor.parse_linux_disk_kind("sda1", "0") == "sata_ssd"
    assert doctor.parse_linux_disk_kind("", "0") == "unknown"
    assert doctor._block_base_name("nvme0n1p3") == "nvme0n1" and doctor._block_base_name("sda1") == "sda" and doctor._block_base_name("mmcblk0p1") == "mmcblk0"
    info = doctor.detect_storage_kind(tmp_path)
    assert info["kind"] in ("nvme", "sata_ssd", "hdd", "unknown")


def test_parse_comfy_extra_args():
    p = doctor.parse_comfy_extra_args(["--normalvram", "--LOWVRAM", "--highvram", "--async-offload", "--fast-disk"])
    assert p["deprecated_normalvram"] and p["noop_lowvram"] and p["disables_dynamic"] == ["--highvram"]
    assert p["async_offload_explicit"] == ["--async-offload"] and p["fast_disk"] is True
    assert doctor.parse_comfy_extra_args(None)["deprecated_normalvram"] is False


def _checks_by_id(checks):
    return {c["id"]: c for c in checks}


def test_doctor_v2_checks_with_probes(cfg, tmp_path):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("x", encoding="utf-8")
    cfg.set("comfyui.path", str(comfy))
    cfg.set("comfyui.extra_args", ["--normalvram", "--lowvram"])
    cfg.set("paths.models_root", str(tmp_path / "models"))
    (tmp_path / "models").mkdir()
    probes = {
        "torch": lambda py: {"torch": "2.7.0", "cuda_version": "12.8", "cuda_available": True, "arch_list": ["sm_120"], "gpu_name": "RTX 5070 Laptop", "capability": [12, 0]},
        "port_open": lambda h, p: False,
        "pagefile": lambda: {"available": False, "note": "skip"},
        "long_paths": lambda: {"available": False, "note": "skip"},
        "admin": False,
        "storage": lambda p: {"kind": "nvme", "detail": "device=nvme0n1p3"},
        "ram_mb": 65536,
        "runner": lambda cmd, **kw: type("R", (), {"returncode": 0, "stdout": "RTX 5070 Laptop GPU, 580.10, 8192\n", "stderr": ""})(),
    }
    checks = _checks_by_id(doctor.run_checks(cfg, probes=probes, runner=probes["runner"]))
    assert checks["model_storage"]["status"] == "ok" and "NVMe" in checks["model_storage"]["detail"]
    assert checks["comfy_cli_flags"]["status"] == "fail" and "normalvram" in checks["comfy_cli_flags"]["detail"]
    assert checks["async_offload"]["status"] == "ok" and "64.0GB" in checks["async_offload"]["detail"] and "--async-offload" in checks["async_offload"]["detail"]
    assert "wangp_version" in checks and checks["wangp_version"]["status"] in ("warn", "ok")
    # 修复：移除 --normalvram，先备份配置
    fixes = doctor.plan_fixes(list(checks.values()), cfg)
    assert any(f["id"] == "remove_deprecated_flags" for f in fixes)
    res = doctor.apply_fixes(cfg, ["remove_deprecated_flags"], None)
    assert cfg.get("comfyui.extra_args") == ["--lowvram"]
    assert res["backup_id"] and Path(cfg.backup_dir / res["backup_id"] / "manifest.json").exists()
    # 再次检查：不再是 fail
    probes2 = dict(probes)
    checks2 = _checks_by_id(doctor.run_checks(cfg, probes=probes2, runner=probes["runner"]))
    assert checks2["comfy_cli_flags"]["status"] == "warn" and "--lowvram" in checks2["comfy_cli_flags"]["detail"]
    # 低内存建议 / SATA / 未知
    probes_small = dict(probes, ram_mb=16384, storage=lambda p: {"kind": "sata_ssd", "detail": "rotational=0"})
    c3 = _checks_by_id(doctor.run_checks(cfg, probes=probes_small, runner=probes["runner"]))
    assert c3["async_offload"]["status"] == "warn" and "--disable-async-offload" in c3["async_offload"]["suggestion"]
    assert c3["model_storage"]["status"] == "warn" and "NVMe" in c3["model_storage"]["suggestion"]


def test_doctor_wangp_version_check(cfg, tmp_path):
    wp = tmp_path / "wangp"
    wp.mkdir()
    (wp / "README.md").write_text("## 27th of December 2026: WanGP v24.10 - Leftovers\n", encoding="utf-8")
    cfg.set("wangp.path", str(wp))
    probes = {"torch": lambda py: {"error": "none"}, "port_open": lambda h, p: False, "pagefile": lambda: {"available": False, "note": "x"}, "long_paths": lambda: {"available": False, "note": "x"}, "admin": False, "ram_mb": 32768, "storage": lambda p: {"kind": "nvme", "detail": ""}, "runner": lambda cmd, **kw: type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})()}
    c = _checks_by_id(doctor.run_checks(cfg, probes=probes, runner=probes["runner"]))
    assert c["wangp_version"]["status"] == "ok" and "v24.10" in c["wangp_version"]["detail"] and "Smart Inputs Chunker" in c["wangp_version"]["detail"]


def test_pip_snapshot_diff_and_update_flow(cfg, tmp_path, monkeypatch):
    comp = tmp_path / "ComfyUI"
    (comp / ".git").mkdir(parents=True)
    (comp / ".git" / "HEAD").write_text("abcdef1234567890\n", encoding="utf-8")
    cfg.set("comfyui.path", str(comp))
    before_txt = "torch==2.7.0\nnumpy==2.1.0\nsafetensors==0.4.5\nother==1.0\n"
    after_txt = "torch==2.8.0\nnumpy==2.1.0\nsafetensors==0.4.5\nother==1.0\n"
    state = {"calls": 0}

    def runner(cmd, **kw):
        if "freeze" in cmd:
            state["calls"] += 1
            out = before_txt if state["calls"] == 1 else after_txt
            return type("R", (), {"returncode": 0, "stdout": out, "stderr": ""})()
        if cmd[:2] == ["git", "pull"]:
            return type("R", (), {"returncode": 0, "stdout": "Already up to date.", "stderr": ""})()
        return type("R", (), {"returncode": 1, "stdout": "", "stderr": "unexpected"})()

    res = doctor.run_component_update(cfg, "comfyui", runner=runner)
    assert res["ok"] is True and res["rollback_point"] == "abcdef123456"
    snap = res["env_snapshot"]
    assert snap["before_ok"] and snap["after_ok"] and Path(snap["before"]).exists() and Path(snap["before"]).name == "pip_freeze_before.txt"
    assert any(c["package"] == "torch" and c["before"] == "2.7.0" and c["after"] == "2.8.0" for c in snap["changed"])
    assert any("torch 2.7.0 → 2.8.0" in w for w in snap["warnings"])
    backup_id = Path(res["backup_dir"]).name
    cmd = doctor.restore_env_command(backup_id, cfg)
    assert "torch==2.7.0" in cmd["command"] and "numpy==2.1.0" in cmd["command"]
    with pytest.raises(FileNotFoundError):
        doctor.restore_env_command("doctor_nope", cfg)
    # diff 纯函数
    d = doctor.diff_pip_freeze({"numpy": "2.0"}, {"numpy": "2.1", "newpkg": "1.0"})
    assert any(c["package"] == "numpy" and c["critical"] for c in d["changed"])
    assert len(d["warnings"]) == 1 and "numpy 2.0 → 2.1" in d["warnings"][0]  # 新装包不告警，只告警关键包版本变动


# ---------------- 下载器 / 冒烟测试 / 模型清单 ----------------
def test_preallocate_keeps_file_size(tmp_path):
    p = tmp_path / "big.part"
    r = preallocate_file(p, 4 * 1024 * 1024)
    assert r["method"] in ("fallocate_keep_size", "none", "windows_file_allocation_info")
    if p.exists():
        assert p.stat().st_size == 0  # KEEP_SIZE：不改变逻辑大小，不会破坏断点续传
    assert preallocate_file(tmp_path / "x.part", 0)["ok"] is False


def test_download_with_resume_result_has_prealloc(tmp_path):
    class Resp:
        status_code = 200
        headers = {"content-length": "5"}

        def iter_bytes(self, n):
            yield b"hello"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Cli:
        def head(self, url, headers=None):
            return type("H", (), {"status_code": 200, "headers": {"content-length": "5", "accept-ranges": "bytes"}})()

        def stream(self, method, url, headers=None):
            return Resp()

    dest = tmp_path / "m.bin"
    res = download_with_resume("https://example.com/m.bin", dest, client=Cli(), preallocate=True)
    assert res["ok"] is True and dest.read_bytes() == b"hello" and "prealloc" in res
    # 第二次：已存在不覆盖（铁律）
    res2 = download_with_resume("https://example.com/m.bin", dest, client=Cli())
    assert res2["ok"] is False and res2["error"] == "already_exists"


def test_smoke_test_file_formats(tmp_path):
    # safetensors 合法
    header = {"__metadata__": {"format": "pt"}, "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}
    hb = json.dumps(header).encode()
    good = tmp_path / "good.safetensors"
    good.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 8)
    r = smoke_test_file(good, "good.safetensors")
    assert r["ok"] is True and r["kind"] == "safetensors" and r["tensors"] == 1
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 2)
    assert smoke_test_file(bad, "bad.safetensors")["ok"] is False
    # GGUF：魔数 + 大小阈值
    g = tmp_path / "m.gguf"
    g.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * (11 * 1024 * 1024))
    rg = smoke_test_file(g, "m.gguf")
    assert rg["ok"] is True and rg["gguf_version"] == 3
    g2 = tmp_path / "fake.gguf"
    g2.write_bytes(b"NOPE" + b"\x00" * 100)
    assert smoke_test_file(g2, "fake.gguf")["ok"] is False
    assert smoke_test_file(tmp_path / "missing.bin")["ok"] is False
    # LoRA 冒烟顺带回报架构
    lora = tmp_path / "ink_lora.safetensors"
    hdr = {"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0"}, "t1": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}
    hb2 = json.dumps(hdr).encode()
    lora.write_bytes(struct.pack("<Q", len(hb2)) + hb2 + b"\x00" * 8)
    rl = smoke_test_file(lora, "ink_lora.safetensors")
    assert rl["ok"] and rl["architecture"] == "SDXL"


def test_catalog_has_v2_models_and_gguf_folder(cfg):
    items = {it["key"]: it for it in build_catalog(cfg)}
    gguf = items["flux2_klein_4b_gguf_q4"]
    assert gguf["filename"] == "flux-2-klein-4b-Q4_K_M.gguf" and gguf["size_bytes"] == 2_600_000_000
    assert "Apache-2.0" in gguf["license"] and "ComfyUI-GGUF" in gguf["note"]
    assert "unsloth/FLUX.2-klein-4B-GGUF" in gguf["source"] and gguf["mirror_url"].startswith(cfg.hf_endpoint)
    assert gguf["target_folder"] == "gguf_unet" and gguf["vram_8gb"]["level"] == "recommended"
    zi = items["zimage_turbo_nvfp4"]
    assert zi["filename"] == "z_image_turbo_nvfp4.safetensors" and zi["size_bytes"] == 4_510_000_000
    assert "Apache-2.0" in zi["license"] and "NVFP4" in zi["name"] and "Blackwell" in zi["note"]
    assert zi["mirror_url"].startswith(cfg.hf_endpoint) and "Comfy-Org/z_image_turbo" in zi["mirror_url"]
    from app.downloader import target_folder

    assert target_folder(cfg.get("paths.models_root"), "gguf_unet", "a.gguf").name == "unet"
    assert target_folder(cfg.get("paths.models_root"), "diffusion_models", "a.safetensors").name == "diffusion_models"


def test_smoke_api_endpoint(cfg, tmp_path):
    cfg.set("paths.models_root", str(tmp_path / "models"))
    d = tmp_path / "models" / "unet"
    d.mkdir(parents=True)
    (d / "flux-2-klein-4b-Q4_K_M.gguf").write_bytes(b"GGUF" + (3).to_bytes(4, "little") + b"\x00" * (11 * 1024 * 1024))
    ctx = AppContext(cfg)
    client = TestClient(create_app(cfg, ctx))
    r = client.post("/api/v2/models/smoke", json={"filename": "flux-2-klein-4b-Q4_K_M.gguf", "model_type": "gguf_unet"})
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["kind"] == "gguf"
    assert client.post("/api/v2/models/smoke", json={"filename": "missing.gguf"}).status_code == 404


# ---------------- 版本 / 前端对齐 ----------------
def test_version_and_static_alignment():
    assert __version__ == "4.3.1" and VERSION == "4.3.1"
    root = Path(__file__).resolve().parent.parent
    html = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "v4.3.1" in html and 'data-tab="storyboard"' in html and 'data-tab="loras"' in html
    for needle in ("/api/v2/storyboard/split", "/api/v2/loras", "/api/v2/reverse/backends", "/api/v2/bridge/setup-card", "/api/v2/experimental", "/api/v2/reverse/polish"):
        assert needle in js, needle
    assert "api/v2/bridge" in html and "bridgeEnabled" in html


def test_diagnostics_exclude_bridge_token_and_version(cfg):
    ctx = AppContext(cfg)
    ctx.config.set("bridge.token", "bridge-token-fixture-abc123")
    ctx.config.set("network.civitai_api_key", "civitai-key-fixture-xyz")
    checks = doctor.run_checks(ctx.config, probes={"torch": lambda py: {"error": "x"}, "port_open": lambda h, p: False, "pagefile": lambda: {"available": False, "note": "x"}, "long_paths": lambda: {"available": False, "note": "x"}, "admin": False, "ram_mb": 32768, "storage": lambda p: {"kind": "nvme", "detail": ""}, "runner": lambda cmd, **kw: type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})()})
    bundle = doctor.build_diagnostic_bundle(ctx.config, checks)
    text = json.dumps(bundle, ensure_ascii=False)
    assert "bridge-token-fixture-abc123" not in text and "civitai-key-fixture-xyz" not in text
    assert bundle["app_version"] == "4.3.1" and bundle["secrets_included"] is False and bundle["bridge_token_included"] is False
