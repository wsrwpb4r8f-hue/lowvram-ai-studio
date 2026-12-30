import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import doctor


def make_safetensors(path: Path, tensors=None, truncate=False):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    tensors = tensors or {"a": 8, "b": 16}
    for name, nbytes in tensors.items():
        header[name] = {"dtype": "F32", "shape": [nbytes // 4], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hb = json.dumps(header).encode("utf-8")
    data = b"\x00" * offset
    blob = struct.pack("<Q", len(hb)) + hb + data
    if truncate:
        blob = blob[:-4]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def test_safetensors_info_ok_and_truncated(tmp_path):
    p = make_safetensors(tmp_path / "good.safetensors")
    info = doctor.safetensors_info(p)
    assert info["ok"] is True and info["tensors"] == 2
    bad = make_safetensors(tmp_path / "bad.safetensors", truncate=True)
    info2 = doctor.safetensors_info(bad)
    assert info2["ok"] is False and "不符" in info2["error"]
    garbage = tmp_path / "garbage.safetensors"
    garbage.write_bytes(b"not a real file")
    assert doctor.safetensors_info(garbage)["ok"] is False


def test_scan_models(tmp_path, cfg):
    models = tmp_path / "models"
    make_safetensors(models / "checkpoints" / "sd_xl_base_1.0.safetensors")
    make_safetensors(models / "loras" / "style.safetensors")
    (models / "upscale_models").mkdir(parents=True)
    (models / "upscale_models" / "RealESRGAN_x4plus.pth").write_bytes(b"x" * 100)
    inv = doctor.scan_models(models)
    assert inv["exists"] and inv["total_files"] == 3
    assert inv["categories"]["checkpoints"][0]["integrity"] == "ok"
    assert "pickle" in inv["categories"]["upscale_models"][0]["integrity"]
    assert not doctor.scan_models(tmp_path / "missing")["exists"]


def test_find_duplicate_models_by_full_sha(tmp_path):
    a = make_safetensors(tmp_path / "r1" / "same.safetensors")
    b = tmp_path / "r2" / "renamed_copy.safetensors"
    b.parent.mkdir(parents=True)
    b.write_bytes(a.read_bytes())
    c = tmp_path / "r1" / "different.safetensors"
    c.write_bytes(a.read_bytes() + b"\x01")
    res = doctor.find_duplicate_models([tmp_path / "r1", tmp_path / "r2"], min_size=1)
    assert len(res["groups"]) == 1
    files = res["groups"][0]["files"]
    assert len(files) == 2
    assert "sha256" in res["groups"][0] and "不会自动删除" in res["groups"][0]["suggestion"]


def test_run_checks_detects_missing_sm120(cfg, tmp_path):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    (comfy / "main.py").write_text("x")
    (comfy / "comfyui_version.py").write_text('__version__ = "0.16.0"')
    wangp = tmp_path / "WanGP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text("x")
    cfg.set("comfyui.path", str(comfy))
    cfg.set("comfyui.python", "/fake/python")
    cfg.set("wangp.path", str(wangp))

    def runner(cmd, **kw):
        if cmd and cmd[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 5070 Laptop GPU, 575.10, 8188\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    probes = {
        "runner": runner,
        "torch": lambda py: {"torch": "2.6.0+cu124", "cuda_available": True, "cuda_version": "12.4", "arch_list": ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90"], "gpu_name": "NVIDIA GeForce RTX 5070 Laptop GPU", "capability": [12, 0]},
        "pagefile": lambda: {"available": True, "physical_total_mb": 32768, "commit_total_mb": 40000, "commit_limit_mb": 65000},
        "long_paths": lambda: {"available": True, "enabled": True},
        "admin": False,
        "port_open": lambda h, p: False,
        "disks": [str(tmp_path)],
        "models": doctor.scan_models,
    }
    checks = doctor.run_checks(cfg, probes=probes, runner=runner)
    by_id = {c["id"]: c for c in checks}
    assert by_id["torch"]["status"] == "fail"
    assert "sm_120" in by_id["torch"]["detail"] + by_id["torch"]["suggestion"]
    assert "cu128" in by_id["torch"]["suggestion"]
    # 驱动 575 < 580 提醒 cu130 需要 580+
    assert by_id["nvidia_driver"]["status"] == "warn" and "580" in by_id["nvidia_driver"]["suggestion"]
    assert by_id["comfyui"]["status"] == "ok" and "0.16.0" in by_id["comfyui"]["detail"]
    assert by_id["wangp"]["status"] == "ok"
    assert by_id["long_paths"]["status"] == "ok"
    assert by_id["pagefile"]["status"] == "ok"


def test_run_checks_passes_with_sm120(cfg, tmp_path):
    probes = {
        "torch": lambda py: {"torch": "2.10.0+cu130", "cuda_available": True, "cuda_version": "13.0", "arch_list": ["sm_120", "sm_90"], "gpu_name": "RTX 5070 Laptop", "capability": [12, 0]},
        "pagefile": lambda: {"available": False, "note": "skip"},
        "long_paths": lambda: {"available": True, "enabled": True},
        "admin": False,
        "port_open": lambda h, p: True,
        "disks": [str(tmp_path)],
        "runner": lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr=""),
    }
    checks = doctor.run_checks(cfg, probes=probes, runner=probes["runner"])
    by_id = {c["id"]: c for c in checks}
    assert by_id["torch"]["status"] == "ok" and "sm_120 ✓" in by_id["torch"]["detail"]


def test_plan_fixes_backup_apply_rollback(cfg, tmp_path):
    cfg.set("paths.cache_root", "C:\\cache")
    cfg.save()
    checks = [{"id": "cache_location", "name": "缓存", "status": "fail", "detail": "C:\\cache", "suggestion": "", "severity": "error"}]
    fixes = doctor.plan_fixes(checks, cfg)
    assert any(f["id"] == "move_cache_paths" for f in fixes)
    # 不应用时只列计划
    manifest = doctor.apply_fixes(cfg, ["move_cache_paths"])
    assert manifest["applied"] == ["move_cache_paths"]
    assert cfg.get("paths.cache_root") != "C:\\cache"
    assert Path(manifest["files"][0]["backup"]).exists()
    backups = doctor.list_backups(cfg)
    assert backups and backups[0]["backup_id"] == manifest["backup_id"]
    # 回滚恢复旧配置
    res = doctor.rollback(cfg, manifest["backup_id"])
    assert res["restored"]
    cfg2 = type(cfg)(config_path=cfg.path, work_root=cfg.work_root)
    assert cfg2.get("paths.cache_root") == "C:\\cache"


def test_diagnostic_bundle_redacts_secrets(cfg, tmp_path):
    cfg.set("network.civitai_api_key", "civ-TOP-SECRET-123456")
    cfg.set("network.hf_token", "test-hf-token-987654")
    cfg.set("comfyui.path", "E:\\Users\\baobao\\ComfyUI")
    checks = doctor.run_checks(cfg, probes={"torch": lambda py: {"error": "no"}, "pagefile": lambda: {"available": False}, "long_paths": lambda: {"available": False}, "admin": False, "port_open": lambda h, p: False, "disks": ["/"], "runner": lambda c, **k: SimpleNamespace(returncode=1, stdout="", stderr="")})
    bundle = doctor.build_diagnostic_bundle(cfg, checks)
    s = json.dumps(bundle, ensure_ascii=False)
    assert "civ-TOP-SECRET-123456" not in s
    assert "test-hf-token-987654" not in s
    assert bundle["secrets_included"] is False
    assert "baobao" not in s
    assert doctor.redact_path("E:\\Users\\baobao\\ComfyUI") == "E:\\***\\ComfyUI"


def test_git_commit_and_update_plan(cfg, tmp_path):
    comfy = tmp_path / "ComfyUI"
    (comfy / ".git" / "refs" / "heads").mkdir(parents=True)
    (comfy / ".git" / "HEAD").write_text("ref: refs/heads/master\n")
    (comfy / ".git" / "refs" / "heads" / "master").write_text("abcdef1234567890abcdef1234567890abcdef12\n")
    (comfy / "main.py").write_text("x")
    cfg.set("comfyui.path", str(comfy))
    plan = doctor.plan_update(cfg, "comfyui")
    assert plan["is_git"] is True and plan["commit"] == "abcdef123456"
    assert "git pull" in " ".join(plan["steps"])

    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="Already up to date.", stderr="")

    (comfy / "extra_model_paths.yaml").write_text("x: 1")
    res = doctor.run_component_update(cfg, "comfyui", runner=runner)
    assert res["ok"] is True and res["rollback_point"] == "abcdef123456"
    assert any(c[0] == "git" for c in calls)
    assert Path(res["backup_dir"]).exists()
