# 低显存 AI 工作台 — 安装（PowerShell 版，供高级用户/被 bat 调用）
# 运行： powershell -NoProfile -ExecutionPolicy Bypass -File .\安装_低显存AI工作台.ps1
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = $null
$portable = "E:\ComfyUI_windows_portable\python_embeded\python.exe"
if (Test-Path $portable) { $py = $portable }
elseif (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" }
elseif (Get-Command python -ErrorAction SilentlyContinue) { $py = "python" }
if (-not $py) {
    Write-Host "[错误] 没有找到 Python。下一步：安装 Python 3.11/3.12，或用 ComfyUI 便携版的 python_embeded\python.exe 运行 install_core.py" -ForegroundColor Red
    exit 1
}
Write-Host "低显存 AI 工作台 — 开始安装（不删除/不移动任何旧文件，修改配置前自动备份）" -ForegroundColor Cyan
if ($py -eq "py") {
    & py -3 "$here\installer\install_core.py" @args
} else {
    & $py "$here\installer\install_core.py" @args
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "[失败] 安装未完成，请按上面中文提示处理；不懂就把本窗口内容发给助手。" -ForegroundColor Red
    exit 1
}
Write-Host "安装完成：双击桌面「低显存AI工作台」即可打开。" -ForegroundColor Green
