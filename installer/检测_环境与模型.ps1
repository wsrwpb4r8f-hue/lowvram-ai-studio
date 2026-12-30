# 低显存 AI 工作台 — 环境与模型检测（PowerShell 版，只读）
# 运行： powershell -NoProfile -ExecutionPolicy Bypass -File .\检测_环境与模型.ps1
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = $null
$venvCandidates = @("$here\..\venv\Scripts\python.exe", "$here\..\..\venv\Scripts\python.exe")
foreach ($c in $venvCandidates) { if (Test-Path $c) { $py = $c; break } }
if (-not $py -and (Get-Command py -ErrorAction SilentlyContinue)) { $py = "py" }
if (-not $py -and (Get-Command python -ErrorAction SilentlyContinue)) { $py = "python" }
if (-not $py) {
    Write-Host "[错误] 没找到 Python。下一步：先双击安装_低显存AI工作台.bat。" -ForegroundColor Red
    exit 1
}
$script = Join-Path $here "detect_env.py"
if (-not (Test-Path $script)) {
    Write-Host "[错误] 找不到 detect_env.py。下一步：重新运行安装脚本。" -ForegroundColor Red
    exit 1
}
if ($py -eq "py") { & py -3 $script @args } else { & $py $script @args }
if ($LASTEXITCODE -ne 0) {
    Write-Host "[失败] 检测出错，请把本窗口内容发给助手。" -ForegroundColor Red
    exit 1
}
Write-Host "检测完成：报告已保存到 工作目录\检测报告\，把 TXT 内容复制发给助手即可。" -ForegroundColor Green
