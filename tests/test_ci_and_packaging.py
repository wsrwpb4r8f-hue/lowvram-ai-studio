"""v3.0.0 CI / Release / 打包脚本测试（静态检查 + 真实打包两次比哈希）。"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
REL = ROOT / ".github" / "workflows" / "release.yml"
SPEC = ROOT / "packaging" / "lowvram_studio.spec"


def test_workflows_exist_and_are_tab_free():
    for p in (CI, REL):
        assert p.exists(), p
        raw = p.read_bytes()
        assert b"\t" not in raw, f"{p} 不能用制表符（YAML 必须空格缩进）"
        text = raw.decode("utf-8")
        assert "on:" in text and "jobs:" in text
        assert "runs-on: ubuntu-latest" in text


def test_ci_runs_all_required_checks():
    text = CI.read_text(encoding="utf-8")
    for needle in (
        "python -m pytest",
        "node --check app/static/app.js",
        "package_release.py --verify-only",
        "package_release.py --out dist",
        "sha256sum -c SHA256SUMS.txt",
        "ffmpeg",
        "fonts-wqy-zenhei",
        "unpack",
    ):
        assert needle in text, needle
    # 解压后要复跑全套测试（不是只看文件在不在）
    assert text.count("python -m pytest") >= 2


def test_release_is_gated_and_checksummed():
    text = REL.read_text(encoding="utf-8")
    assert 'tags: ["v*"]' in text
    assert "needs: [test]" in text
    assert "needs: [test, package]" in text  # 发布必须等测试 + 打包都过（不留半套）
    assert "SHA256SUMS.txt" in text and "sha256sum -c" in text
    assert "attest-build-provenance" in text
    assert "id-token: write" in text and "attestations: write" in text and "contents: write" in text
    assert "gh release create" in text
    # Windows 免环境构建是手动的可选项，且必须在 Windows runner 上
    assert "windows-latest" in text and "build_windows" in text


def test_pyinstaller_spec_covers_known_pitfalls():
    text = SPEC.read_text(encoding="utf-8")
    for needle in ("collect_all(pkg)", "webview", "pythonnet", "clr_loader", "uvicorn.loops.auto", "app/static", "COLLECT"):
        assert needle in text, needle
    launcher = (ROOT / "packaging" / "launcher.py").read_text(encoding="utf-8")
    assert "freeze_support" in launcher and "desktop.main" in launcher


def test_repo_is_clean():
    import importlib.util

    spec = importlib.util.spec_from_file_location("pkgrel", ROOT / "scripts" / "package_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    problems = mod.check_clean(ROOT)
    assert problems == [], problems
    assert mod.read_version() == "4.3.2"


def test_package_is_deterministic_and_clean(tmp_path):
    import subprocess
    import sys

    a = tmp_path / "a"
    b = tmp_path / "b"
    for out in (a, b):
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "package_release.py"), "--out", str(out)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
    za = a / "lowvram-ai-studio-v4.3.2.zip"
    zb = b / "lowvram-ai-studio-v4.3.2.zip"
    assert za.exists() and zb.exists()
    assert hashlib.sha256(za.read_bytes()).hexdigest() == hashlib.sha256(zb.read_bytes()).hexdigest()
    sums = (a / "SHA256SUMS.txt").read_text(encoding="utf-8").strip()
    assert sums.endswith("lowvram-ai-studio-v4.3.2.zip")
    assert hashlib.sha256(za.read_bytes()).hexdigest() == sums.split()[0]

    names = zipfile.ZipFile(za).namelist()
    assert all(n.startswith("lowvram-ai-studio/") for n in names)
    joined = "\n".join(names)
    assert "lowvram-ai-studio/SHA256SUMS.txt" in joined
    assert "lowvram-ai-studio/app/server.py" in joined
    assert "lowvram-ai-studio/tests/test_audio_pipeline.py" in joined
    assert "lowvram-ai-studio/RESEARCH_V3.md" in joined
    for bad in (".git/", "__pycache__", ".pytest_cache", "config.local.json", ".zip"):
        assert bad not in joined, bad
    assert "https:" not in joined

    # 包内 SHA256SUMS 必须与内容一致
    z = zipfile.ZipFile(za)
    inner = z.read("lowvram-ai-studio/SHA256SUMS.txt").decode("utf-8")
    lines = [line for line in inner.splitlines() if line.strip()]
    assert len(lines) == len(z.namelist()) - 1  # 除 SHA256SUMS.txt 外每文件一行
    for line in lines[:5] + lines[-5:]:
        digest, path = line.split("  ", 1)
        assert not path.startswith("lowvram-ai-studio/")  # 相对包根，解压进目录即可校验
        assert hashlib.sha256(z.read("lowvram-ai-studio/" + path)).hexdigest() == digest
    # .github 的 workflow 必须随包发出去（否则用户拿不到 CI/Release 定义）
    assert "lowvram-ai-studio/.github/workflows/ci.yml" in joined
