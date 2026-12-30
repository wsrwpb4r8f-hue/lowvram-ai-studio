@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 检测_环境与模型
cd /d "%~dp0"

echo ============================================================
echo   低显存 AI 工作台 — 环境与模型检测（只读，不改任何东西）
echo   报告会同时显示在屏幕并保存为 TXT
echo   明天先跑这个，把 TXT 内容贴回给助手即可
echo ============================================================
echo.

rem ---- 找 Python ----
set "PY="
if exist "%~dp0venv\Scripts\python.exe" set "PY=%~dp0venv\Scripts\python.exe"
if not defined PY if exist "%~dp0..\venv\Scripts\python.exe" set "PY=%~dp0..\venv\Scripts\python.exe"
if not defined PY (
  where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [错误] 没找到 Python，无法运行检测。
  echo   下一步：先双击安装_低显存AI工作台.bat，或用 ComfyUI 便携版自带 python_embeded\python.exe 运行 detect_env.py。
  pause
  exit /b 1
)

rem ---- 找 detect_env.py ----
set "SCRIPT="
if exist "%~dp0installer\detect_env.py" set "SCRIPT=%~dp0installer\detect_env.py"
if not defined SCRIPT if exist "%~dp0detect_env.py" set "SCRIPT=%~dp0detect_env.py"
if not defined SCRIPT if exist "%~dp0..\installer\detect_env.py" set "SCRIPT=%~dp0..\installer\detect_env.py"
if not defined SCRIPT if exist "%~dp0程序\installer\detect_env.py" set "SCRIPT=%~dp0程序\installer\detect_env.py"
if not defined SCRIPT (
  echo [错误] 找不到 detect_env.py。
  echo   下一步：重新双击安装_低显存AI工作台.bat（它会复制程序文件到工作目录\程序）。
  pause
  exit /b 1
)

echo [1/2] 使用 Python：%PY%
echo [2/2] 开始检测（可能需要 10-40 秒，请稍等）...
echo.
%PY% "%SCRIPT%" %*
if errorlevel 1 (
  echo.
  echo [失败] 检测脚本出错。
  echo   原因：见上面的中文报错；常见是配置里的路径写错或磁盘不可读。
  echo   下一步：把本窗口内容复制发给助手。
  echo.
  pause
  exit /b 1
)

echo.
echo ============================================================
echo 检测完成：TXT 报告和 JSON 诊断包已保存到 工作目录\检测报告\
echo 请把 TXT 里的文字全选复制，直接发给助手（里面不含任何密钥）。
echo ============================================================
pause
exit /b 0
