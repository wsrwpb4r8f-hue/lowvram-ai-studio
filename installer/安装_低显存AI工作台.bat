@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 安装_低显存AI工作台
cd /d "%~dp0"

echo ============================================================
echo   低显存 AI 工作台 — 一键安装（全程中文）
echo   铁律：不移动 / 不删除 / 不覆盖你的 ComfyUI、WanGP、模型和旧快捷方式
echo   程序、虚拟环境、缓存、临时文件全部放在 E 盘（或你选的非 C 盘）
echo ============================================================
echo.

rem ---- 1. 找 Python 3.10+（优先 ComfyUI 便携版自带 python_embeded）----
set "PY="
if exist "E:\ComfyUI_windows_portable\python_embeded\python.exe" set "PY=E:\ComfyUI_windows_portable\python_embeded\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [错误] 没有找到 Python。
  echo   原因：系统里没装 Python，或没加入 PATH。
  echo   下一步：到 python.org 下载 Python 3.11 或 3.12（安装时勾选 Add python.exe to PATH），
  echo           或者直接双击 ComfyUI 便携版目录里的 python_embeded\python.exe 运行：
  echo           "installer\install_core.py"
  echo.
  pause
  exit /b 1
)
echo [1/3] 使用 Python：%PY%
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo [错误] Python 版本太低（需要 3.10 及以上）。
  echo   下一步：安装 Python 3.11/3.12 后再双击本脚本。
  pause
  exit /b 1
)

rem ---- 2. 调用安装核心（自动探测 ComfyUI / WanGP，找不到会弹窗让你选文件夹）----
echo [2/3] 开始安装：自动探测 ComfyUI 和 WanGP（探测不到会弹窗让你选文件夹）...
echo       安装过程不会删除任何东西；修改配置前会先自动备份。
echo.
set "INSTALLER=%~dp0installer\install_core.py"
if not exist "%INSTALLER%" set "INSTALLER=%~dp0install_core.py"
%PY% "%INSTALLER%" %*
if errorlevel 1 (
  echo.
  echo [失败] 安装没有完成。
  echo   原因：请看上面最后一条带 ❌ 的中文说明。
  echo   下一步：按提示处理后重新双击本脚本；如果看不懂，把本窗口内容复制发给助手。
  echo.
  pause
  exit /b 1
)

echo.
echo [3/3] 安装脚本执行完毕。
echo   - 桌面已新增（或已存在）快捷方式：低显存AI工作台
echo   - 下一步请双击：检测_环境与模型.bat ，然后把报告发给助手
echo.
pause
exit /b 0
