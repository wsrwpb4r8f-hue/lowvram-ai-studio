import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_node():
    p = shutil.which("node")
    if p:
        return p
    for cand in (Path("/workspace/.tools/node22/bin/node"), Path("/usr/local/bin/node")):
        if cand.exists():
            return str(cand)
    return None


def test_frontend_js_syntax():
    node = find_node()
    assert node, "node 未找到，无法做 JS 语法检查"
    res = subprocess.run([node, "--check", str(ROOT / "app" / "static" / "app.js")], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_frontend_html_has_required_ids():
    html = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    for tid in ("tab-image", "tab-video", "tab-launcher", "tab-models", "tab-replicate", "tab-tools", "tab-gallery", "tab-queue", "tab-doctor", "tab-settings"):
        assert f'id="{tid}"' in html
    for kw in ("选风格", "中文→英文", "手机遥控", "打开原版界面", "环境医生", "再抽一张"):
        assert kw in html or kw in (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "/static/style.css" in html and "/static/app.js" in html
    # 不引用任何外网 CDN（完全离线可用）
    assert "http://" not in html and "https://" not in html


def test_bat_scripts_encoding_and_structure():
    bats = [ROOT / "安装_低显存AI工作台.bat", ROOT / "检测_环境与模型.bat", ROOT / "installer" / "安装_低显存AI工作台.bat", ROOT / "installer" / "检测_环境与模型.bat", ROOT / "启动_低显存AI工作台.bat"]
    for p in bats:
        raw = p.read_bytes()
        assert raw.startswith(b"@echo off"), p
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{p} bat 不能带 BOM"
        assert b"chcp 65001" in raw, p
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), f"{p} 必须全部 CRLF"
        text = raw.decode("utf-8")  # 必须能按 UTF-8 解码
        low = text.lower()
        # 铁律：安装/启动脚本不删除任何东西
        assert "del " not in low and "rd /s" not in low and "rmdir" not in low, p
        assert "erase " not in low, p
    for bp in (ROOT / "安装_低显存AI工作台.bat", ROOT / "installer" / "安装_低显存AI工作台.bat"):
        install = bp.read_text(encoding="utf-8")
        assert "install_core.py" in install and "installer" in install
    for bp in (ROOT / "检测_环境与模型.bat", ROOT / "installer" / "检测_环境与模型.bat"):
        detect = bp.read_text(encoding="utf-8")
        assert "detect_env.py" in detect
    launch = (ROOT / "启动_低显存AI工作台.bat").read_text(encoding="utf-8")
    for var in ("HF_HOME", "PIP_CACHE_DIR", "UV_CACHE_DIR", "UV_LINK_MODE", "TORCH_HOME", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "GRADIO_TEMP_DIR", "TEMP", "TMP", "npm_config_cache"):
        assert var in launch, var
    assert "app.desktop" in launch


def test_ps1_scripts_bom_crlf():
    for name in ("安装_低显存AI工作台.ps1", "检测_环境与模型.ps1"):
        p = ROOT / "installer" / name
        raw = p.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{name} 需 UTF-8 BOM（Windows PowerShell 5.1 才能正确读中文）"
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
        text = raw.decode("utf-8-sig")
        assert "install_core.py" in text or "detect_env.py" in text


def test_gitignore_covers_secrets_models_paths():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pat in ("config.local.json", "*.safetensors", "*.ckpt", "__pycache__", ".venv", ".pytest_cache", "成品/", "*.lnk"):
        assert pat in gi, pat


def test_license_mit_and_readme_discloses_wangp():
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in lic
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "WanGP" in readme and "不打包" in readme
    assert "Apache" in readme and "RealESRGAN" in readme


def test_installer_core_env_all_non_c(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT))
    from installer import install_core

    env = install_core.build_env_map("E:\\低显存AI工作台")
    assert install_core.check_env_not_on_c(env) == []
    assert env["HF_HOME"].startswith("E:\\")
    assert env["PIP_CACHE_DIR"].startswith("E:\\")
    assert env["UV_CACHE_DIR"].startswith("E:\\") and env["UV_LINK_MODE"] == "copy"
    assert env["GRADIO_TEMP_DIR"].startswith("E:\\")
    assert env["TEMP"].startswith("E:\\") and env["TMP"].startswith("E:\\")
    assert env["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert install_core.is_on_c("C:\\Users\\x")
    assert not install_core.is_on_c("E:\\x")


def test_installer_dry_run(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT))
    from installer import install_core

    class Args:
        work_root = str(tmp_path / "wr")
        comfy = ""
        wangp = ""
        dry_run = True
        no_dialog = True
        skip_pip = True
        allow_c = False

    res = install_core.run_install(Args(), interactive=False)
    assert res["ok"] is True
    assert res["work_root"] == str(tmp_path / "wr")
    assert any("非 C 盘" in s["title"] for s in res["steps"])
    # dry-run 不创建文件
    assert not (tmp_path / "wr").exists()
    # C 盘会被拒绝（Windows 语义下）
    class ArgsC(Args):
        work_root = "C:\\badtarget"

    if install_core.os.name == "nt":
        assert install_core.run_install(ArgsC(), interactive=False)["ok"] is False


def test_probe_and_copy_helpers(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT))
    from installer import install_core

    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes").mkdir(parents=True)
    (comfy / "main.py").write_text("x")
    wangp = tmp_path / "WanGP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text("x")
    assert install_core.probe_comfy([str(comfy.parent)]) == str(comfy)
    assert install_core.probe_wangp([str(wangp)]) in (str(wangp), None)
    # 复制不覆盖已有文件
    src = tmp_path / "src"
    (src / "app").mkdir(parents=True)
    (src / "app" / "a.py").write_text("new")
    dst = tmp_path / "dst"
    (dst / "app").mkdir(parents=True)
    (dst / "app" / "a.py").write_text("old")
    r = install_core.copy_app_files(src, dst)
    assert r["copied"] == 0 and r["skipped"] == 1
    assert (dst / "app" / "a.py").read_text() == "old"
    # 写配置先备份
    r1 = install_core.write_config(str(dst), str(comfy), str(wangp))
    r2 = install_core.write_config(str(dst), str(comfy), str(wangp))
    backups = list((dst / "备份").glob("config.local.json.*.bak"))
    assert len(backups) >= 1
    data = json.loads((dst / "config.local.json").read_text(encoding="utf-8"))
    assert data["comfyui"]["path"] == str(comfy)
    assert data["paths"]["output_dir"].endswith("成品")


import json  # noqa: E402
