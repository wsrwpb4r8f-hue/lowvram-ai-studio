"""v4.0.0 静态/集成检查：前端↔后端 API 路由对齐、YAML 解析、.bat/.ps1、spec、版本与 UI 要素。"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from app.server import AppContext, create_app

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
CSS = (ROOT / "app" / "static" / "style.css").read_text(encoding="utf-8")


def _collect_routes(app):
    """FastAPI 新版把 include_router 存成 _IncludedRouter，需要展开才算到 bridge 等子路由。"""
    out = []
    for r in app.routes:
        orig = getattr(r, "original_router", None)
        if orig is not None:
            out.extend(getattr(orig, "routes", []))
        else:
            out.append(r)
    return out


def _route_templates(cfg):
    ctx = AppContext(cfg)
    app = create_app(ctx=ctx)
    out = []
    for r in _collect_routes(app):
        p = getattr(r, "path", "")
        if p.startswith("/api"):
            out.append(p)
    return out


def test_every_frontend_api_literal_exists_in_backend(cfg):
    templates = _route_templates(cfg)
    assert len(templates) > 70
    pats = []
    for t in templates:
        rx = "^" + re.sub(r"\\\{[^}]+\\\}", "[^/]+", re.escape(t)) + "/?$"
        pats.append((t, re.compile(rx)))

    def matches(lit: str) -> bool:
        if lit.endswith("/"):
            return any(t.startswith(lit) for t in templates)
        return any(t == lit or t.startswith(lit + "/") or rx.match(lit) for t, rx in pats)

    literals = set()
    for raw in re.findall(r'"(/api/[^"]*)"', JS):
        lit = raw.split("?")[0].split("'")[0].split("$")[0].strip()
        if lit and not lit.endswith("//"):
            literals.add(lit)
    assert len(literals) > 60, f"应从 app.js 提取到大量 /api 路径，实际 {len(literals)}"
    missing = sorted(l for l in literals if not matches(l))
    assert missing == [], f"app.js 引用了后端不存在的 API 路径：{missing}"
    # v4 新路径必须都在前端真实调用
    for must in ("/api/v2/projects", "/api/v2/wildcards", "/api/v2/wildcards/preview", "/api/v2/backup/list", "/api/v2/backup/create", "/api/v2/backup/restore", "/api/gallery"):
        assert must in JS, must


def test_v4_ui_elements_present():
    for html_id in (
        "palette", "paletteInput", "paletteList", "btnPalette", "projectSelect",
        "tab-projects", "projList", "projDetail", "projEditor", "btnProjCreate",
        "galTag", "galRatingMin", "galModel", "galTemplate", "galDateFrom", "galDateTo", "galSort", "galPerPage",
        "btnGalPrev", "btnGalNext", "galPageInfo", "galProjectBadge", "compareBox",
        "imgWildcardMode", "imgWildcardSeed", "btnWildcardPreview", "wildcardPreview",
        "vidWildcardMode", "sbWildcardMode", "gridWildcardMode", "gridWildcardSeed",
        "wcLibName", "wcLibText", "btnWcSave", "wcLibList", "wildcardDir",
        "backupNote", "btnBackupCreate", "btnBackupCreateSecrets", "btnBackupReload", "backupList", "backupResult",
    ):
        assert f'id="{html_id}"' in HTML, f"index.html 缺少 #{html_id}"


def test_frontend_v4_features_code_checks():
    # 前后对比滑块：纯 CSS/JS、range 键盘可操作、clip-path 分割
    assert "function makeCompareSlider" in JS and "class=\"cs-range\"" in JS and "cs-after" in JS
    assert ".compare-slider" in CSS and "clip-path: inset" in CSS and ".cs-range" in CSS
    assert 'type="range" min="0" max="100" value="50" step="1"' in JS
    # 命令面板快捷键：Ctrl/⌘+K、方向键、Enter、Esc
    assert "e.ctrlKey || e.metaKey" in JS and 'e.key === "k" || e.key === "K"' in JS
    assert "ArrowDown" in JS and "ArrowUp" in JS and "Escape" in JS
    # /free 释放显存与打开 ComfyUI 命令
    assert '"/api/comfy/free"' in JS and "/free" in JS and "openComfyNative" in JS
    # 全局未捕获 Promise 拒绝兵底
    assert "unhandledrejection" in JS
    # 审计修复：保存成片工程不再强制新建（sbDraft = true 只应出现在拆分新剧本处一次）
    assert JS.count("state.sbDraft = true") == 1
    assert "state.sbDraft = true;\n      const p = await sbEnsureProject" not in JS


def test_html_no_external_links():
    assert "http://" not in HTML and "https://" not in HTML
    assert "//cdn" not in HTML


@pytest.mark.parametrize("wf", ["ci.yml", "release.yml"])
def test_github_workflows_parse_as_yaml(wf):
    p = ROOT / ".github" / "workflows" / wf
    text = p.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict) and data.get("jobs"), f"{wf} 解析失败或缺 jobs"
    assert ("on" in data) or (True in data), f"{wf} 缺少触发器 on:"
    for job in data["jobs"].values():
        assert isinstance(job, dict) and "steps" in job
    assert "python -m pytest" in text
    assert "node --check" in text or "node22" in text or "node" in text


def test_bat_and_ps1_encoding_and_zero_delete():
    bats = sorted(set((ROOT / "installer").glob("*.bat")) | set(ROOT.glob("*.bat")))
    assert len(bats) >= 5, [b.name for b in bats]
    for bat in bats:
        raw = bat.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{bat.name} 不应带 BOM"
        text = raw.decode("utf-8")
        assert "\r\n" in text and text.replace("\r\n", "").count("\n") == 0, f"{bat.name} 必须全 CRLF"
        assert "chcp 65001" in text.lower(), f"{bat.name} 缺 chcp 65001"
        low = text.lower()
        for banned in ("del ", "del/", "rmdir ", "rd /s", "erase ", "remove-item", "shutil.rmtree"):
            assert banned not in low, f"{bat.name} 出现删除命令 {banned!r}"
    ps1s = sorted((ROOT / "installer").glob("*.ps1"))
    assert len(ps1s) >= 2
    for ps1 in ps1s:
        raw = ps1.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{ps1.name} 需要 UTF-8 BOM"
        text = raw.decode("utf-8-sig")
        assert "\r\n" in text and text.replace("\r\n", "").count("\n") == 0, f"{ps1.name} 必须全 CRLF"
        low = text.lower()
        for banned in ("remove-item", "rmdir", "del ", "rd /s", "erase "):
            assert banned not in low, f"{ps1.name} 出现删除命令 {banned!r}"


def test_spec_hiddenimports_cover_all_app_modules_and_v4():
    spec = (ROOT / "packaging" / "lowvram_studio.spec").read_text(encoding="utf-8")
    assert "v4.3.1" in spec
    stems = [p.stem for p in sorted((ROOT / "app").glob("*.py")) if p.stem != "__init__"]
    missing = [m for m in stems if f'"app.{m}"' not in spec]
    assert missing == [], f"spec hiddenimports 缺少模块：{missing}"
    for m in ("app.projects", "app.wildcards", "app.backup_center", "app.audio_pipeline", "app.grid_matrix", "app.video_post", "app.agentdeck_bridge"):
        assert f'"{m}"' in spec, m
    assert "launcher.py" in spec and "app/static" in spec


def test_version_alignment_across_docs():
    assert "v4.3.1" in (ROOT / "README.md").read_text(encoding="utf-8")[:400]
    assert "v4.3.1" in (ROOT / "REPORT.md").read_text(encoding="utf-8")[:600]
    assert "v4.3.1" in HTML
    assert (ROOT / "AUDIT_V4.md").exists()
    audit = (ROOT / "AUDIT_V4.md").read_text(encoding="utf-8")
    assert "回归测试" in audit and "ComfyUI" in audit
    assert "4.0.0" in (ROOT / "requirements.txt").read_text(encoding="utf-8") or "yaml" in (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
