"""v4.0.0 配置与工程备份 / 恢复中心测试（脱敏、校验、路径穿越拦截、回滚点、API）。"""
from __future__ import annotations

import json
import stat
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.backup_center import (
    MANIFEST_NAME,
    SCHEMA,
    BackupCenter,
    BackupError,
    allowed_restore_target,
    is_safe_member,
    redact_config_data,
)
from app.projects import ProjectStore
from app.server import AppContext, create_app


@pytest.fixture
def populated(cfg, tmp_path):
    cfg.set("network.hf_token", "hf-SECRET-123")
    cfg.set("network.civitai_api_key", "civ-SECRET-456")
    cfg.set("bridge.token", "bridge-SECRET-789")
    cfg.set("lan.password_hash", "hash-SECRET-abc")
    cfg.set("comfyui.path", str(tmp_path / "ComfyUI"))
    cfg.save()
    data = Path(cfg.data_dir)
    (data / "library.json").write_text(json.dumps({"characters": [{"id": "c1", "name": "小兰"}], "prompts": []}, ensure_ascii=False), encoding="utf-8")
    (data / "lora_library.json").write_text(json.dumps({"favorites": ["lora1"], "notes": {"lora1": "好看"}}), encoding="utf-8")
    (data / "wildcards").mkdir(parents=True, exist_ok=True)
    (data / "wildcards" / "光影.txt").write_text("清晨逆光\n夜晚霓虹\n", encoding="utf-8")
    (data / "storyboards").mkdir(parents=True, exist_ok=True)
    (data / "storyboards" / "sb1.json").write_text(json.dumps({"id": "sb1", "title": "短片"}), encoding="utf-8")
    ps = ProjectStore(data)
    ps.create("项目甲", "备份测试")
    return cfg


def test_redact_and_safe_helpers():
    cfg = {"network": {"hf_token": "x", "civitai_api_key": "y"}, "bridge": {"token": "z"}, "lan": {"password_hash": "h", "password_salt": "s"}}
    out, red = redact_config_data(cfg)
    assert out["network"]["hf_token"] == "" and out["bridge"]["token"] == "" and out["lan"]["password_hash"] == ""
    assert "network.hf_token" in red and "bridge.token" in red
    assert is_safe_member("data/wildcards/光影.txt") and not is_safe_member("../evil.txt") and not is_safe_member("/abs.txt")
    assert not is_safe_member("C:/evil.txt") and not is_safe_member("data\\..\\evil.txt") and not is_safe_member("a//b")
    assert allowed_restore_target("config.local.json") and allowed_restore_target("data/library.json")
    assert allowed_restore_target("data/wildcards/光影.txt") and allowed_restore_target("data/storyboards/sb1.json")
    assert not allowed_restore_target("app/server.py") and not allowed_restore_target("data/../../evil.txt")
    assert not allowed_restore_target("data/wildcards/evil.exe") and not allowed_restore_target("data/secret.txt")


def test_create_sanitized_backup_and_verify(populated):
    cfg = populated
    bc = BackupCenter(cfg)
    info = bc.create_backup(note="日常备份")
    assert info["ok"] and info["secrets_included"] is False
    assert "network.hf_token" in info["redacted_keys"] and "bridge.token" in info["redacted_keys"]
    assert "不含" in info["warning"] or "已默认脱敏" in info["warning"]
    zpath = Path(info["path"])
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        assert MANIFEST_NAME in names
        assert {"config.local.json", "data/library.json", "data/lora_library.json", "data/wildcards/光影.txt", "data/storyboards/sb1.json", "data/projects.json"} <= names
        cfgtext = z.read("config.local.json").decode("utf-8")
        assert "hf-SECRET-123" not in cfgtext and "civ-SECRET-456" not in cfgtext and "bridge-SECRET-789" not in cfgtext and "hash-SECRET-abc" not in cfgtext
        m = json.loads(z.read(MANIFEST_NAME).decode("utf-8"))
        assert m["schema"] == SCHEMA and m["secrets_included"] is False
        assert m["files"]["data/library.json"]["sha256"] and m["files_count"] == len(m["files"])
    v = bc.verify_backup(info["name"])
    assert v["ok"] and v["files_checked"] == len(m["files"]) and v["errors"] == []
    # 列表
    items = bc.list_backups()
    assert items and items[0]["name"] == info["name"] and items[0]["valid"] is True and items[0]["secrets_included"] is False


def test_include_secrets_requires_explicit_and_marks_warning(populated):
    cfg = populated
    bc = BackupCenter(cfg)
    info = bc.create_backup(include_secrets=True, note="含密钥")
    assert info["secrets_included"] is True and "不要外发" in info["warning"]
    with zipfile.ZipFile(info["path"]) as z:
        cfgtext = z.read("config.local.json").decode("utf-8")
        assert "hf-SECRET-123" in cfgtext
        m = json.loads(z.read(MANIFEST_NAME))
        assert m["secrets_included"] is True and m["redacted_keys"] == []
    v = bc.verify_backup(info["name"])
    assert v["ok"] and v["secrets_included"] is True


def test_restore_sanitized_backup_keeps_current_secrets_and_rollback_point(populated, tmp_path):
    cfg = populated
    bc = BackupCenter(cfg)
    info = bc.create_backup(note="恢复源")
    # 备份之后：改坏数据与配置
    data = Path(cfg.data_dir)
    (data / "library.json").write_text(json.dumps({"characters": [], "prompts": []}), encoding="utf-8")
    (data / "wildcards" / "光影.txt").write_text("被改了\n", encoding="utf-8")
    (data / "storyboards" / "sb1.json").unlink()
    cfg.set("comfyui.path", str(Path(cfg.work_root) / "被改了"))
    cfg.set("network.hf_token", "hf-NEW-CURRENT")
    cfg.save()

    res = bc.restore_backup(info["name"])
    assert res["ok"] and res["restored_count"] >= 5 and "data/library.json" in res["restored"]
    # 数据恢复
    lib = json.loads((data / "library.json").read_text(encoding="utf-8"))
    assert lib["characters"][0]["name"] == "小兰"
    assert (data / "wildcards" / "光影.txt").read_text(encoding="utf-8").strip().splitlines() == ["清晨逆光", "夜晚霓虹"]
    assert (data / "storyboards" / "sb1.json").exists()
    assert json.loads((data / "projects.json").read_text(encoding="utf-8"))["items"][0]["name"] == "项目甲"
    # 配置恢复（非密钥字段回到备份值），但当前密钥不能被脱敏备份清空
    cfg2 = type(cfg)(config_path=cfg.path, work_root=cfg.work_root)
    assert cfg2.get("comfyui.path") == str(tmp_path / "ComfyUI")
    assert cfg2.get("network.hf_token") == "hf-NEW-CURRENT"
    assert cfg2.get("network.civitai_api_key") == "civ-SECRET-456"
    assert cfg2.get("bridge.token") == "bridge-SECRET-789"
    # 自动回滚点：包含恢复前的真实状态（含密钥），且被标注为 rollback
    assert res["rollback_point"]
    rb_path = Path(cfg.backup_dir) / res["rollback_point"]
    assert rb_path.exists()
    with zipfile.ZipFile(rb_path) as z:
        assert "hf-NEW-CURRENT" in z.read("config.local.json").decode("utf-8")
        assert json.loads(z.read("data/library.json"))["characters"] == []
    kinds = {b["name"]: b["kind"] for b in bc.list_backups()}
    assert kinds[res["rollback_point"]] == "rollback"
    # 用回滚点反悔：数据回到恢复前（坏）的状态
    rb = bc.restore_backup(res["rollback_point"])
    assert rb["ok"]
    assert json.loads((data / "library.json").read_text(encoding="utf-8"))["characters"] == []


def _build_zip(path: Path, files: dict[str, bytes], manifest_files: dict[str, dict], extra_names: list[str] | None = None, symlink_names: list[str] | None = None) -> None:
    manifest = {"schema": SCHEMA, "app_version": "4.0.0", "created_at": 0, "kind": "manual", "note": "", "secrets_included": False, "redacted_keys": [], "files": manifest_files, "files_count": len(manifest_files)}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(MANIFEST_NAME, json.dumps(manifest))
        for rel, data in files.items():
            z.writestr(rel, data)
        for rel in extra_names or []:
            z.writestr(rel, b"X")
        for rel in symlink_names or []:
            zi = zipfile.ZipInfo(rel)
            zi.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(zi, "/etc/passwd")


def test_tampered_backup_fails_verification_and_restore(populated):
    cfg = populated
    bc = BackupCenter(cfg)
    info = bc.create_backup()
    zpath = Path(info["path"])
    # 解出再篡改 library.json 内容（manifest 不变）
    with zipfile.ZipFile(zpath) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["data/library.json"] = members["data/library.json"] + b" "
    with zipfile.ZipFile(zpath, "w") as z:
        for n, d in members.items():
            z.writestr(n, d)
    v = bc.verify_backup(info["name"])
    assert v["ok"] is False and any("SHA-256" in e or "大小不符" in e for e in v["errors"])
    before = (Path(cfg.data_dir) / "library.json").read_bytes()
    with pytest.raises(BackupError) as exc:
        bc.restore_backup(info["name"])
    assert "拒绝恢复" in str(exc.value)
    assert (Path(cfg.data_dir) / "library.json").read_bytes() == before, "校验失败的备份绝不能覆盖当前数据"


def test_zip_slip_and_non_whitelist_members_are_rejected(populated, tmp_path):
    cfg = populated
    bc = BackupCenter(cfg)
    # 1) ../ 路径穿越
    p1 = Path(cfg.backup_dir) / "backup_eviltraversal_0001.zip"
    _build_zip(p1, {"../evil.txt": b"pwn"}, {"../evil.txt": {"sha256": __import__("hashlib").sha256(b"pwn").hexdigest(), "size": 3}})
    v1 = bc.verify_backup(p1.name)
    assert v1["ok"] is False and any("非法路径" in e for e in v1["errors"])
    with pytest.raises(BackupError):
        bc.restore_backup(p1.name)
    assert not (Path(cfg.data_dir).parent / "evil.txt").exists()
    # 2) 绝对路径
    p2 = Path(cfg.backup_dir) / "backup_abs_0002.zip"
    _build_zip(p2, {"/tmp/abs_evil.txt": b"pwn"}, {"/tmp/abs_evil.txt": {"sha256": __import__("hashlib").sha256(b"pwn").hexdigest(), "size": 3}})
    assert bc.verify_backup(p2.name)["ok"] is False
    # 3) 不在白名单（想覆盖 app 代码）
    p3 = Path(cfg.backup_dir) / "backup_code_0003.zip"
    data = b"print('pwn')"
    _build_zip(p3, {"app/server.py": data}, {"app/server.py": {"sha256": __import__("hashlib").sha256(data).hexdigest(), "size": len(data)}})
    v3 = bc.verify_backup(p3.name)
    assert v3["ok"] is False and any("白名单" in e for e in v3["errors"])
    with pytest.raises(BackupError):
        bc.restore_backup(p3.name)
    # 4) 符号链接条目
    p4 = Path(cfg.backup_dir) / "backup_link_0004.zip"
    _build_zip(p4, {}, {}, symlink_names=["data/wildcards/link.txt"])
    v4 = bc.verify_backup(p4.name)
    assert v4["ok"] is False and any("符号链接" in e for e in v4["errors"])
    # 5) zip 炸弹上限（把上限调小来测）
    p5 = Path(cfg.backup_dir) / "backup_bomb_0005.zip"
    big = b"0" * 50000
    _build_zip(p5, {"data/library.json": big}, {"data/library.json": {"sha256": __import__("hashlib").sha256(big).hexdigest(), "size": len(big)}})
    assert bc.verify_backup(p5.name, max_total=1000)["ok"] is False
    assert bc.verify_backup(p5.name, max_entries=0)["ok"] is False


def test_resolve_name_blocks_traversal(populated):
    bc = BackupCenter(populated)
    for bad in ("../x.zip", "a/b.zip", "a\\b.zip", "..zip", "", "x.txt"):
        with pytest.raises((BackupError, FileNotFoundError)):
            bc._resolve_name(bad)
    with pytest.raises(FileNotFoundError):
        bc.verify_backup("backup_nope.zip")
    # 不是 zip 的文件
    badzip = Path(populated.backup_dir) / "backup_broken.zip"
    badzip.write_bytes(b"not a zip")
    v = bc.verify_backup("backup_broken.zip")
    assert v["ok"] is False and any("zip" in e for e in v["errors"])


def test_backup_api_flow(populated, tmp_path):
    cfg = populated
    ctx = AppContext(cfg)
    with TestClient(create_app(ctx=ctx)) as c:
        r = c.post("/api/v2/backup/create", json={"note": "接口备份"})
        assert r.status_code == 200
        info = r.json()
        assert info["ok"] and info["secrets_included"] is False
        name = info["name"]
        lst = c.get("/api/v2/backup/list").json()
        assert lst["items"][0]["name"] == name
        v = c.get("/api/v2/backup/verify", params={"name": name}).json()
        assert v["ok"] is True
        # 含密钥需要 confirm_secrets=true
        assert c.post("/api/v2/backup/create", json={"include_secrets": True}).status_code == 400
        r2 = c.post("/api/v2/backup/create", json={"include_secrets": True, "confirm_secrets": True})
        assert r2.status_code == 200 and r2.json()["secrets_included"] is True
        # 恢复必须 confirm=true
        assert c.post("/api/v2/backup/restore", json={"name": name}).status_code == 400
        (Path(cfg.data_dir) / "library.json").write_text("{}", encoding="utf-8")
        rr = c.post("/api/v2/backup/restore", json={"name": name, "confirm": True})
        assert rr.status_code == 200 and rr.json()["ok"] and rr.json()["rollback_point"]
        assert json.loads((Path(cfg.data_dir) / "library.json").read_text(encoding="utf-8"))["characters"][0]["name"] == "小兰"
        # 下载
        d = c.get(f"/api/v2/backup/download/{name}")
        assert d.status_code == 200 and d.headers["content-type"].startswith("application/zip") and len(d.content) > 100
        assert c.get("/api/v2/backup/verify", params={"name": "../x.zip"}).status_code == 400
        assert c.get("/api/v2/backup/verify", params={"name": "backup_nope.zip"}).status_code == 404
        assert c.post("/api/v2/backup/restore", json={"name": "../x.zip", "confirm": True}).status_code == 400
