"""一键配置与工程备份 / 恢复中心（v4.0.0）。

打包内容（全部是工作台自己的小型 JSON / 文本配置，不打模型、不打成品媒体）：
  - ``config.local.json``：**默认脱敏**——把 HF Token / Civitai API Key / 桥接 Token /
    局域网密码哈希清空，并在清单里写明 ``redacted_keys``；只有用户明确二次确认
    （``include_secrets=True`` + ``confirm_secrets=True``）才原样打包，并醒目标注
    「仅限本机保存，不要外发」。
  - 数据目录里的配置与工程：提示词库 / 角色卡（library.json）、LoRA 收藏备注
    （lora_library.json）、偏好与本地统计（preferences.json）、画廊索引
    （gallery_index.json）、项目索引（projects.json）、通配符词库（wildcards/*.txt）、
    成片工程（storyboards/*.json）、队列状态。

安全铁律：
  - 备份 zip 带 ``manifest.json``（每个文件的 SHA-256 + 大小）与整包清单；
  - **恢复前先做完整性校验**（逐文件 SHA-256、文件数/总大小上限防 zip 炸弹）；
  - **路径穿越拦截**：拒绝绝对路径、``..``、反斜杠、盘符、符号链接、不在白名单内的条目；
  - **自动先备份当前状态（rollback point）** 再覆盖，绝不盲覆盖；
  - 脱敏备份恢复时：备份里被清空的密钥沿用当前配置里的真值，**不会因为恢复把 API Key 清掉**。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from . import __version__

SCHEMA = "lowvram-backup/4.0"
MANIFEST_NAME = "manifest.json"
MAX_FILE_BYTES = 16 * 1024 * 1024      # 单个文件上限 16MB
MAX_TOTAL_BYTES = 128 * 1024 * 1024   # 解压后总大小上限 128MB
MAX_ENTRIES = 3000

SECRET_PATHS: tuple[tuple[str, ...], ...] = (
    ("network", "hf_token"),
    ("network", "civitai_api_key"),
    ("bridge", "token"),
    ("lan", "password_hash"),
    ("lan", "password_salt"),
)

DATA_FILES = (
    "library.json",
    "lora_library.json",
    "preferences.json",
    "gallery_index.json",
    "projects.json",
    "night_queue.json",
    "video_post_queue.json",
)
DATA_SUBDIRS = (("wildcards", ".txt"), ("storyboards", ".json"))
_SAFE_TXT = re.compile(r"^[\w\u4e00-\u9fff.\-]{1,80}\.txt$")
_SAFE_STORY = re.compile(r"^[A-Za-z0-9_\-]{1,60}\.json$")


class BackupError(ValueError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_path(d: dict, keys: tuple[str, ...], value: Any) -> None:
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur, dict) or k not in cur:
            return
        cur = cur[k]
    if isinstance(cur, dict) and keys[-1] in cur:
        cur[keys[-1]] = value


def _get_path(d: dict, keys: tuple[str, ...]) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return ""
        cur = cur[k]
    return cur


def redact_config_data(data: dict) -> tuple[dict, list[str]]:
    """返回 (脱敏后的配置副本, 被清空的密钥路径列表)。"""
    cfg = copy.deepcopy(data or {})
    redacted: list[str] = []
    for keys in SECRET_PATHS:
        if _get_path(cfg, keys):
            _set_path(cfg, keys, "")
            redacted.append(".".join(keys))
    return cfg, redacted


def is_safe_member(name: str) -> bool:
    """zip 条目名安全检查：只允许正斜杠相对路径，拒绝绝对路径 / .. / 盘符 / 反斜杠 / NUL。"""
    if not name or "\x00" in name:
        return False
    if "\\" in name:
        return False
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        return False
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    return True


def allowed_restore_target(rel: str) -> bool:
    """恢复时只允许写回工作台自己的这几个文件/子目录（白名单）。"""
    if rel == "config.local.json":
        return True
    if not rel.startswith("data/"):
        return False
    sub = rel[len("data/") :]
    if "/" not in sub:
        return sub in DATA_FILES
    folder, _, fname = sub.partition("/")
    if folder == "wildcards":
        return bool(_SAFE_TXT.match(fname))
    if folder == "storyboards":
        return bool(_SAFE_STORY.match(fname))
    return False


class BackupCenter:
    def __init__(self, config, data_dir: str | Path | None = None, backup_dir: str | Path | None = None):
        self.config = config
        self.data_dir = Path(data_dir) if data_dir is not None else Path(config.data_dir)
        self.backup_dir = Path(backup_dir) if backup_dir is not None else Path(config.backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 收集要备份的文件 ----------------
    def collect_files(self, *, include_secrets: bool = False) -> tuple[dict[str, bytes], list[str]]:
        files: dict[str, bytes] = {}
        cfg_data, redacted = redact_config_data(self.config.data)
        if include_secrets:
            cfg_data = copy.deepcopy(self.config.data)
            redacted = []
        files["config.local.json"] = json.dumps(cfg_data, ensure_ascii=False, indent=2).encode("utf-8")
        for name in DATA_FILES:
            p = self.data_dir / name
            try:
                if p.is_file() and p.stat().st_size <= MAX_FILE_BYTES:
                    files[f"data/{name}"] = p.read_bytes()
            except OSError:
                continue
        for folder, ext in DATA_SUBDIRS:
            d = self.data_dir / folder
            if not d.is_dir():
                continue
            for p in sorted(d.glob(f"*{ext}")):
                try:
                    if not p.is_file() or p.is_symlink() or p.stat().st_size > MAX_FILE_BYTES:
                        continue
                    rel = f"data/{folder}/{p.name}"
                    if not allowed_restore_target(rel):
                        continue
                    files[rel] = p.read_bytes()
                except OSError:
                    continue
        return files, redacted

    # ---------------- 创建备份 ----------------
    def create_backup(self, *, include_secrets: bool = False, note: str = "", kind: str = "manual") -> dict:
        files, redacted = self.collect_files(include_secrets=include_secrets)
        now = time.time()
        manifest: dict[str, Any] = {
            "schema": SCHEMA,
            "app_version": __version__,
            "created_at": now,
            "created_str": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "kind": kind,
            "note": str(note or "")[:200],
            "secrets_included": bool(include_secrets),
            "redacted_keys": redacted,
            "files": {rel: {"sha256": _sha256(data), "size": len(data)} for rel, data in sorted(files.items())},
            "files_count": len(files),
            "total_bytes": sum(len(v) for v in files.values()),
            "warning": "包含明文密钥（HF Token / Civitai Key / 桥接 Token / 局域网密码哈希）：仅限本机保存，不要外发、不要提交到 Git！" if include_secrets else "已默认脱敏：不含任何 API Key / Token / 密码哈希，可安全外发。",
        }
        stamp = time.strftime("%Y%m%d_%H%M%S")
        tag = {"manual": "", "rollback": "_rollback", "auto": "_auto"}.get(kind, "")
        sec = "_secrets" if include_secrets else ""
        name = f"backup_{stamp}{sec}{tag}_{uuid.uuid4().hex[:4]}.zip"
        target = (self.backup_dir / name).resolve()
        if self.backup_dir.resolve() not in target.parents:
            raise BackupError("备份路径越界")
        tmp = target.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, indent=2))
            for rel, data in sorted(files.items()):
                z.writestr(rel, data)
        os.replace(tmp, target)
        return {
            "ok": True,
            "name": name,
            "path": str(target),
            "sha256": _sha256_file(target),
            "bytes": target.stat().st_size,
            "files": len(files),
            "secrets_included": bool(include_secrets),
            "redacted_keys": redacted,
            "kind": kind,
            "created_str": manifest["created_str"],
            "note": str(note or "")[:200],
            "warning": manifest["warning"],
        }

    # ---------------- 列表 ----------------
    def _resolve_name(self, name: str) -> Path:
        n = str(name or "").strip()
        if not n or n != Path(n).name or not n.lower().endswith(".zip") or "/" in n or "\\" in n or ".." in n:
            raise BackupError("备份文件名不合法（只接受本备份目录里的 .zip 文件名）")
        root = self.backup_dir.resolve()
        p = (root / n).resolve()
        if root not in p.parents:
            raise BackupError("备份路径越界")
        if not p.is_file():
            raise FileNotFoundError(f"找不到备份：{n}")
        return p

    def list_backups(self) -> list[dict]:
        out: list[dict] = []
        if not self.backup_dir.is_dir():
            return out
        for p in sorted(self.backup_dir.glob("backup_*.zip"), key=lambda x: x.stat().st_mtime, reverse=True):
            info: dict[str, Any] = {
                "name": p.name,
                "path": str(p),
                "size_bytes": p.stat().st_size,
                "mtime": p.stat().st_mtime,
                "valid": False,
                "kind": "",
                "created_str": "",
                "note": "",
                "files_count": 0,
                "secrets_included": None,
                "redacted_keys": [],
                "error": "",
            }
            try:
                with zipfile.ZipFile(p) as z:
                    m = json.loads(z.read(MANIFEST_NAME).decode("utf-8"))
                if isinstance(m, dict) and m.get("schema") == SCHEMA:
                    info.update(
                        valid=True,
                        kind=m.get("kind", ""),
                        created_str=m.get("created_str", ""),
                        note=m.get("note", ""),
                        files_count=int(m.get("files_count") or 0),
                        secrets_included=bool(m.get("secrets_included")),
                        redacted_keys=m.get("redacted_keys") or [],
                        app_version=m.get("app_version", ""),
                    )
                else:
                    info["error"] = "manifest 不是本工作台的备份格式"
            except Exception as exc:
                info["error"] = f"读取失败：{exc}"
            out.append(info)
        return out

    # ---------------- 校验 ----------------
    def verify_backup(self, name: str, *, max_total: int = MAX_TOTAL_BYTES, max_entries: int = MAX_ENTRIES) -> dict:
        path = self._resolve_name(name)
        errors: list[str] = []
        warnings: list[str] = []
        manifest: dict | None = None
        checked = 0
        try:
            with zipfile.ZipFile(path) as z:
                infos = z.infolist()
                if len(infos) > max_entries:
                    errors.append(f"条目数 {len(infos)} 超过上限 {max_entries}（疑似异常压缩包）")
                total = 0
                for zi in infos:
                    if zi.is_dir():
                        errors.append(f"不允许目录条目：{zi.filename}")
                        continue
                    if not is_safe_member(zi.filename):
                        errors.append(f"非法路径条目（疑似路径穿越）：{zi.filename!r}")
                        continue
                    mode = (zi.external_attr >> 16) & 0o170000
                    if mode == stat.S_IFLNK:
                        errors.append(f"不允许符号链接条目：{zi.filename}")
                        continue
                    total += zi.file_size
                    if zi.file_size > MAX_FILE_BYTES:
                        errors.append(f"条目过大：{zi.filename}（{zi.file_size} 字节）")
                if total > max_total:
                    errors.append(f"解压后总大小 {total} 字节超过上限 {max_total}（疑似 zip 炸弹）")
                if MANIFEST_NAME not in z.namelist():
                    errors.append("缺少 manifest.json")
                else:
                    try:
                        manifest = json.loads(z.read(MANIFEST_NAME).decode("utf-8"))
                    except Exception as exc:
                        errors.append(f"manifest.json 不是合法 JSON：{exc}")
                if isinstance(manifest, dict) and manifest.get("schema") != SCHEMA:
                    errors.append(f"manifest schema 不匹配：{manifest.get('schema')!r}")
                if isinstance(manifest, dict) and not errors:
                    files = manifest.get("files") or {}
                    if not isinstance(files, dict):
                        errors.append("manifest.files 结构不对")
                        files = {}
                    names = set(z.namelist()) - {MANIFEST_NAME}
                    declared = set(files.keys())
                    for rel in sorted(declared):
                        if not is_safe_member(rel):
                            errors.append(f"manifest 里有非法路径：{rel!r}")
                            continue
                        if not allowed_restore_target(rel):
                            errors.append(f"manifest 里有不在白名单内的文件：{rel}")
                            continue
                        if rel not in names:
                            errors.append(f"缺少文件：{rel}")
                            continue
                        data = z.read(rel)
                        exp = files[rel] or {}
                        if int(exp.get("size", -1)) != len(data):
                            errors.append(f"大小不符：{rel}（清单 {exp.get('size')}，实际 {len(data)}）")
                        if str(exp.get("sha256", "")) != _sha256(data):
                            errors.append(f"SHA-256 不符：{rel}")
                        checked += 1
                    extra = sorted(names - declared)
                    for rel in extra:
                        warnings.append(f"清单外的多余文件（恢复时会忽略）：{rel}")
        except BackupError:
            raise
        except FileNotFoundError:
            raise
        except zipfile.BadZipFile as exc:
            errors.append(f"不是有效的 zip：{exc}")
        return {
            "ok": not errors,
            "name": str(name),
            "path": str(path),
            "errors": errors,
            "warnings": warnings,
            "files_checked": checked,
            "manifest": manifest,
            "secrets_included": bool((manifest or {}).get("secrets_included")),
            "redacted_keys": (manifest or {}).get("redacted_keys") or [],
        }

    # ---------------- 恢复 ----------------
    def restore_backup(self, name: str, *, create_rollback: bool = True) -> dict:
        report = self.verify_backup(name)
        if not report["ok"]:
            raise BackupError("备份完整性校验失败，已拒绝恢复：" + "；".join(report["errors"][:6]))
        path = self._resolve_name(name)
        manifest = report["manifest"] or {}
        rollback = None
        warnings: list[str] = []
        if create_rollback:
            # 回滚点包含当前真实配置（含密钥），只留在本机备份目录
            rollback = self.create_backup(include_secrets=True, note=f"恢复 {name} 前的自动回滚点", kind="rollback")
        restored: list[str] = []
        skipped: list[str] = []
        with zipfile.ZipFile(path) as z:
            for rel, meta in sorted((manifest.get("files") or {}).items()):
                if not allowed_restore_target(rel):
                    skipped.append(rel)
                    warnings.append(f"不在白名单，已跳过：{rel}")
                    continue
                data = z.read(rel)
                if _sha256(data) != str((meta or {}).get("sha256", "")):
                    raise BackupError(f"恢复时复核失败（文件被改动）：{rel}")
                if rel == "config.local.json":
                    self._restore_config(data, manifest, warnings)
                else:
                    self._write_atomic(self.data_dir / rel[len("data/") :], data, warnings)
                restored.append(rel)
        # 配置恢复后重新加载，保证内存与磁盘一致
        try:
            self.config.load()
        except Exception:
            pass
        return {
            "ok": True,
            "name": name,
            "restored": restored,
            "restored_count": len(restored),
            "skipped": skipped,
            "warnings": warnings,
            "rollback_point": (rollback or {}).get("name", ""),
            "secrets_included": bool(manifest.get("secrets_included")),
            "note": "已按白名单恢复；恢复前已自动创建回滚点（包含当前真实配置，仅保存在本机备份目录）。"
            + ("" if manifest.get("secrets_included") else " 这份备份是脱敏的：密钥字段沿用你当前的配置，不会被清空。"),
        }

    def _restore_config(self, data: bytes, manifest: dict, warnings: list[str]) -> None:
        try:
            restored = json.loads(data.decode("utf-8"))
        except Exception as exc:
            raise BackupError(f"备份里的 config.local.json 无法解析：{exc}")
        if not isinstance(restored, dict):
            raise BackupError("备份里的 config.local.json 不是对象")
        restored.pop("_backup_redacted", None)
        current = copy.deepcopy(self.config.data)
        if not manifest.get("secrets_included"):
            # 脱敏备份：密钥沿用当前值，绝不因为恢复把密钥清空
            redacted = set(manifest.get("redacted_keys") or [])
            for keys in SECRET_PATHS:
                dotted = ".".join(keys)
                cur_val = _get_path(current, keys)
                if cur_val and (dotted in redacted or not _get_path(restored, keys)):
                    _set_path(restored, keys, cur_val)
            warnings.append("备份为脱敏格式：API Key / Token / 密码哈希已沿用当前配置")
        # 保留当前 work_root（如果备份里是空串）
        if not restored.get("work_root") and current.get("work_root"):
            restored["work_root"] = current["work_root"]
        from .config import deep_merge, DEFAULT_CONFIG

        merged = deep_merge(DEFAULT_CONFIG, restored)
        merged["work_root"] = restored.get("work_root") or self.config.work_root
        tmp = self.config.path.with_suffix(".json.restore.tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.config.path)
        try:
            os.chmod(self.config.path, 0o600)
        except OSError:
            pass

    def _write_atomic(self, target: Path, data: bytes, warnings: list[str]) -> None:
        root = self.data_dir.resolve()
        dest = target.resolve() if target.parent.exists() else (root / target.relative_to(self.data_dir)).resolve()
        if root not in dest.parents:
            warnings.append(f"路径越界，已跳过：{target}")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".restore.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
