# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir 打包规格（v4.3.1，**未在 Windows 上实际跑通**）。

用途：给不想装 Python 的人一个「免环境」的绿色包（onedir 比 onefile 稳：不用每次解压到
%TEMP%、启动快、杀软误报少）。

已知必须处理的坑（依据 2026 年的 spec 实践，见 RESEARCH_V3.md §4.1）：
- uvicorn：`collect_submodules` + 数据文件 + loops/protocols/lifespan 隐藏导入；
- pywebview：`collect_all('webview')`；Windows 后端还要 pythonnet + clr_loader，
  否则报 `Failed to resolve Python.Runtime.Loader.Initialize`；
- 本工作台的 `app/static/*` 必须作为 datas 打进去；
- 入口 `packaging/launcher.py` 里用 `uvicorn.run(app)` 程序化启动、单 worker、只听 127.0.0.1。

构建（Windows）：
    python -m pip install -r requirements.txt pyinstaller
    python -m PyInstaller --noconfirm packaging/lowvram_studio.spec
产物：dist/低显存AI工作台/（直接把整个文件夹压缩发给用户，双击其中的 exe）
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("LOWVRAM_STUDIO_ROOT") or Path(SPECPATH).resolve().parent).resolve()  # noqa: F821
if (ROOT / "app").is_dir() is False and (ROOT.parent / "app").is_dir():
    ROOT = ROOT.parent

sys.path.insert(0, str(ROOT))

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules  # noqa: E402

datas = [(str(ROOT / "app" / "static"), "app/static")]
binaries = []
hiddenimports = [
    "app",
    # v4.1.0：显式列出全部子模块（包括 v2/v3/v4/v4.1 新增），避免动态 import / 按需导入在打包后 MissingModule
    "app.agentdeck_bridge",
    "app.audio_pipeline",
    "app.backup_center",
    "app.comfy_client",
    "app.config",
    "app.desktop",
    "app.doctor",
    "app.downloader",
    "app.error_translator",
    "app.experimental",
    "app.gallery",
    "app.gpu_mutex",
    "app.grid_matrix",
    "app.jobs",
    "app.lan_remote",
    "app.lora_library",
    "app.mask_tools",
    "app.media_tools",
    "app.metadata",
    "app.model_center",
    "app.night_queue",
    "app.oneclick_templates",
    "app.oom_retry",
    "app.preferences",
    "app.processes",
    "app.projects",
    "app.prompt_cards",
    "app.prompt_tools",
    "app.reverse_prompt",
    "app.security",
    "app.server",
    "app.setup_wizard",
    "app.storyboard",
    "app.templates",
    "app.v43_presets",
    "app.video_post",
    "app.vram",
    "app.wangp_client",
    "app.wangp_features",
    "app.wildcards",
    "app.workflows",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "fastapi",
    "starlette",
    "starlette.staticfiles",
    "anyio",
    "anyio._backends._asyncio",
    "httpx",
    "websockets",
    "PIL.Image",
    "numpy",
]

for pkg in ("webview", "pythonnet", "clr_loader"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass
hiddenimports += ["clr", "clr_loader.netfx", "clr_loader.ffi"]

try:
    datas += collect_data_files("uvicorn")
    hiddenimports += collect_submodules("uvicorn")
except Exception:
    pass

a = Analysis(  # noqa: F821
    [str(Path(SPECPATH) / "launcher.py")],  # noqa: F821
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "torchaudio", "matplotlib", "pandas", "pytest", "IPython", "notebook"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="低显存AI工作台",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(  # noqa: F821
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="低显存AI工作台",
)
