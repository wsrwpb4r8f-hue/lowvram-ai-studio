@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 低显存 AI 工作台
set "APP_DIR=%~dp0"
for %%I in ("%APP_DIR%..") do set "WORK_ROOT=%%~fI"

rem ---- 所有缓存 / 临时文件重定向到工作目录（E 盘），不占 C 盘 ----
rem v4.1.0：强制纯英文缓存/临时路径（triton 的 knobs.py 用 UTF-8 读 TRITON_CACHE_DIR，中文路径会崩）
rem v4.3.0（2026-12-30 真机 SSH 会话编码实测）：TRITON_CACHE_DIR 指向中文路径时 SSH 会话编码会把 WanGP 整个弄挂；
rem   纯英文 E:\muse\triton-cache 实测正常 → 这里统一兜底到 <盘符>:\lowvram-studio\cache\triton（纯 ASCII）。
set "CACHE=%~d0\lowvram-studio\cache"
set "TMPDIR=%~d0\lowvram-studio\temp"
set "TEMP=%~d0\lowvram-studio\temp"
set "TMP=%~d0\lowvram-studio\temp"
set "HF_HOME=%CACHE%\huggingface"
set "HUGGINGFACE_HUB_CACHE=%CACHE%\huggingface\hub"
set "PIP_CACHE_DIR=%CACHE%\pip"
set "UV_CACHE_DIR=%CACHE%\uv"
set "UV_LINK_MODE=copy"
set "TORCH_HOME=%CACHE%\torch"
set "TRITON_CACHE_DIR=%CACHE%\triton"
set "TORCHINDUCTOR_CACHE_DIR=%CACHE%\torchinductor"
set "TORCH_EXTENSIONS_DIR=%CACHE%\torch_extensions"
set "CUDA_CACHE_PATH=%CACHE%\cuda"
set "GRADIO_TEMP_DIR=%TMPDIR%\gradio"
set "MPLCONFIGDIR=%CACHE%\matplotlib"
set "npm_config_cache=%CACHE%\npm"
set "PYTHONPYCACHEPREFIX=%CACHE%\pycache"
set "HF_ENDPOINT=https://hf-mirror.com"
set "LOWVRAM_STUDIO_WORK_ROOT=%WORK_ROOT%"
if not exist "%TEMP%" mkdir "%TEMP%" >nul 2>nul
if not exist "%CACHE%" mkdir "%CACHE%" >nul 2>nul

rem ---- 找 Python：优先工作台 venv ----
set "PY=%WORK_ROOT%\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%PY%"=="python" (
  where python >nul 2>nul
  if errorlevel 1 (
    echo [错误] 没找到工作台虚拟环境，也没找到 Python。
    echo   下一步：先双击安装_低显存AI工作台.bat。
    pause
    exit /b 1
  )
)

cd /d "%APP_DIR%"
echo 正在启动 低显存 AI 工作台 ...（关闭窗口即退出并回收工作台启动的子进程）
echo 缓存路径已强制为纯英文：%CACHE% —— 中文路径在 SSH 会话编码下会让 WanGP 崩溃
"%PY%" -m app.desktop %*
if errorlevel 1 (
  echo.
  echo [错误] 工作台启动失败。
  echo   原因：常见是依赖没装好或端口被占用。
  echo   下一步：重新双击安装_低显存AI工作台.bat，或先跑 检测_环境与模型.bat 把报告发给助手。
  pause
  exit /b 1
)
exit /b 0
