"""v3.0.0 首次启动向导测试（只读体检 → 备份 → 写配置，不删任何文件）。"""
from __future__ import annotations

import json
from pathlib import Path

from app import setup_wizard


def make_tree(root: Path) -> dict:
    comfy = root / "ComfyUI"
    comfy.mkdir(parents=True, exist_ok=True)
    (comfy / "main.py").write_text("print('comfy')", encoding="utf-8")
    wangp = root / "WanGP"
    wangp.mkdir(parents=True, exist_ok=True)
    (wangp / "wgp.py").write_text("print('wangp')", encoding="utf-8")
    out = root / "成品"
    out.mkdir(parents=True, exist_ok=True)
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    return {"comfy": comfy, "wangp": wangp, "out": out, "models": models}


def test_check_all_good(cfg, tmp_path):
    t = make_tree(tmp_path)
    cfg.set("comfyui.path", str(t["comfy"]))
    cfg.set("wangp.path", str(t["wangp"]))
    cfg.set("paths.output_dir", str(t["out"]))
    cfg.set("paths.models_root", str(t["models"]))
    cfg.set("paths.ffmpeg", "/usr/local/bin/ffmpeg" if Path("/usr/local/bin/ffmpeg").exists() else "")
    cfg.set("paths.ffprobe", "/usr/local/bin/ffprobe" if Path("/usr/local/bin/ffprobe").exists() else "")
    res = setup_wizard.check(cfg, storage_fn=lambda p: {"kind": "nvme", "detail": ""}, audio_status={"available": ["kokoro_onnx"]})
    ids = [s["id"] for s in res["steps"]]
    assert ids == ["work_root", "comfyui", "wangp", "output", "storage", "ffmpeg", "bridge", "lab", "audio"]
    by_id = {s["id"]: s for s in res["steps"]}
    assert by_id["comfyui"]["status"] == "ok"
    assert by_id["wangp"]["status"] == "ok"
    assert by_id["storage"]["status"] == "ok" and "NVMe" in by_id["storage"]["detail"]
    assert by_id["ffmpeg"]["status"] == "ok"
    assert by_id["audio"]["status"] == "ok"
    assert res["ready"] is True
    assert res["unverified"] is True


def test_check_reports_missing_marker_and_hdd(cfg, tmp_path):
    wrong = tmp_path / "NotComfy"
    wrong.mkdir()
    cfg.set("comfyui.path", str(wrong))
    cfg.set("paths.models_root", str(tmp_path))
    res = setup_wizard.check(cfg, storage_fn=lambda p: {"kind": "hdd", "detail": "机械盘"}, audio_status={"available": []})
    by_id = {s["id"]: s for s in res["steps"]}
    assert by_id["comfyui"]["status"] == "fail" and "main.py" in by_id["comfyui"]["detail"]
    assert by_id["storage"]["status"] == "warn" and "机械硬盘" in by_id["storage"]["detail"]
    assert by_id["audio"]["status"] == "warn"
    assert res["ready"] is False


def test_apply_backs_up_and_keeps_other_keys(cfg, tmp_path):
    t = make_tree(tmp_path)
    cfg.set("network.civitai_api_key", "keep-me-please")
    cfg.set("comfyui.path", str(t["comfy"]))
    cfg.save()
    before = json.loads(Path(cfg.path).read_text(encoding="utf-8"))

    res = setup_wizard.apply(
        cfg,
        {
            "wangp_path": str(t["wangp"]),
            "output_dir": str(t["out"]),
            "models_root": str(t["models"]),
            "ffmpeg": "/usr/local/bin/ffmpeg",
            "mode": "advanced",
            "mark_done": True,
        },
    )
    assert res["ok"] is True
    assert res["backup_path"] and Path(res["backup_path"]).exists()
    assert json.loads(Path(res["backup_path"]).read_text(encoding="utf-8"))["comfyui"]["path"] == str(t["comfy"])
    data = json.loads(Path(cfg.path).read_text(encoding="utf-8"))
    assert data["wangp"]["path"] == str(t["wangp"])
    assert data["paths"]["output_dir"] == str(t["out"])
    assert data["ui"]["mode"] == "advanced" and data["ui"]["wizard_done"] is True
    assert data["network"]["civitai_api_key"] == "keep-me-please"  # 不碰无关字段
    assert data["comfyui"]["path"] == before["comfyui"]["path"]
    assert res["restart_required"] is True
    assert data["setup"]["last_checked_at"] > 0


def test_apply_without_existing_config(tmp_path):
    from app.config import Config

    cfg = Config(config_path=tmp_path / "c.json", work_root=str(tmp_path / "w"))
    res = setup_wizard.apply(cfg, {"output_dir": str(tmp_path / "out")})
    assert res["ok"] is True
    assert res["backup_path"] == ""
    assert Path(cfg.path).exists()
