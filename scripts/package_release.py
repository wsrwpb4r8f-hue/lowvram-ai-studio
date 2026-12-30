#!/usr/bin/env python
"""生成干净发行包 + SHA256SUMS（v4.0.0）。

用法：
    python scripts/package_release.py                 # 生成 ../lowvram-ai-studio-<ver>.zip 与 SHA256SUMS.txt
    python scripts/package_release.py --out dist      # 指定输出目录
    python scripts/package_release.py --verify-only   # 只检查现有仓库是否干净（CI 用）

规则（为什么这么写）：
- **只打包仓库应有的文件**：跳过 `.git`、`__pycache__`、`.pytest_cache`、`config.local.json`、
  模型/成品/日志/备份目录、`*.zip`、以及历史上测试意外生成的 `https:` / `http:` 之类空目录；
- **确定性**：条目按路径排序、固定时间戳、固定权限，同样内容两次打包 SHA256 相同；
- **包内自带 SHA256SUMS.txt**：每个文件的校验和都列出来，解压后可核对；
- 包外再写一份 `SHA256SUMS.txt`（覆盖 zip 本身），用于 GitHub Release 资产。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXED_DATE = (2026, 1, 1, 0, 0, 0)
EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "dist",
    "build",
    "node_modules",
    "成品",
    "缓存",
    "临时",
    "日志",
    "备份",
    "检测报告",
    "models",
    ".cache",
}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".zip", ".log", ".part", ".tmp", ".bak"}
EXCLUDE_NAMES = {"config.local.json", ".DS_Store", "Thumbs.db", "desktop.ini"}
BAD_DIR_RE = re.compile(r"^(https?|file):?$", re.IGNORECASE)
# 允许的「点目录」：.github 里的 workflow 是交付物的一部分
ALLOW_DOT_DIRS = {".github"}


def read_version() -> str:
    text = (ROOT / "app" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not m:
        raise SystemExit("读不到 app/__init__.py 里的 __version__")
    return m.group(1)


def iter_files(root: Path = ROOT) -> list[Path]:
    """按路径排序地列出要打包的文件（稳定顺序 = 稳定哈希）。"""
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        rel_dir = d.relative_to(root)
        # 剪枝：垃圾目录与「https:」这类异常目录
        dirnames[:] = sorted(
            n
            for n in dirnames
            if n not in EXCLUDE_DIRS
            and not BAD_DIR_RE.match(n)
            and (n in ALLOW_DOT_DIRS or not n.startswith("."))
        )
        for name in sorted(filenames):
            p = d / name
            if name in EXCLUDE_NAMES or p.suffix.lower() in EXCLUDE_SUFFIX:
                continue
            if BAD_DIR_RE.match(name):
                continue
            if rel_dir == Path(".") and name.startswith("lowvram-ai-studio") and name.endswith(".zip"):
                continue
            out.append(p)
    return sorted(out, key=lambda p: p.relative_to(root).as_posix())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_clean(root: Path = ROOT) -> list[str]:
    """静态检查：不该进包的东西是否还在仓库里。"""
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if ".git" in d.parts:
            continue
        for name in dirnames + filenames:
            if BAD_DIR_RE.match(name):
                problems.append(f"发现测试残留目录/文件：{d / name}")
            if name in ("config.local.json",) and d == root:
                problems.append(f"仓库根目录出现 {name}（应被 .gitignore 排除，且绝不入库）")
        if "__pycache__" in dirnames and ".git" not in d.parts:
            # __pycache__ 允许存在，但不进包；这里只提示根目录
            if d == root:
                problems.append("仓库根目录有 __pycache__（不会进包，但建议清理）")
    return sorted(set(problems))


def build_zip(out_dir: Path, version: str, root: Path = ROOT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"lowvram-ai-studio-v{version}.zip"
    files = iter_files(root)
    sums: list[str] = []
    prefix = "lowvram-ai-studio"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            rel = p.relative_to(root).as_posix()
            data = p.read_bytes()
            # 包内校验和用「相对包根」的路径：解压后进目录直接 sha256sum -c SHA256SUMS.txt
            sums.append(f"{sha256_bytes(data)}  {rel}")
            info = zipfile.ZipInfo(f"{prefix}/{rel}", date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o644 & 0xFFFF) << 16
            z.writestr(info, data)
        sums_text = "\n".join(sorted(sums, key=lambda line: line.split("  ", 1)[1])) + "\n"
        info = zipfile.ZipInfo(f"{prefix}/SHA256SUMS.txt", date_time=FIXED_DATE)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o644 & 0xFFFF) << 16
        z.writestr(info, sums_text)
    digest = sha256_file(zip_path)
    sums_file = out_dir / "SHA256SUMS.txt"
    sums_file.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    return {
        "ok": True,
        "version": version,
        "zip": str(zip_path),
        "sha256": digest,
        "bytes": zip_path.stat().st_size,
        "files": len(files) + 1,
        "sums": str(sums_file),
        "deterministic": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent))
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    version = read_version()
    problems = check_clean()
    if args.verify_only:
        print(json.dumps({"ok": not problems, "version": version, "problems": problems}, ensure_ascii=False, indent=2))
        return 0 if not problems else 1
    if problems:
        print(json.dumps({"ok": False, "problems": problems}, ensure_ascii=False, indent=2))
        return 1
    res = build_zip(Path(args.out), version)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
