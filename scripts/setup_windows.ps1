<#
.SYNOPSIS
    Richtet Skynet Positivity auf einem lokalen Windows-10/11-PC mit NVIDIA-GPU
    neben CursorTouch/Windows-MCP ein.
#>
param(
    [string]$CudaIndexUrl = "https://download.pytorch.org/whl/cu124",
    [switch]$InstallWindowsMcp
)

$ErrorActionPreference = "Stop"

Write-Host "=== 1/4 Prüfe Python & uv ==="
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installiere uv..."
    pip install --upgrade uv
}

Write-Host "=== 2/4 Erstelle virtuelle Umgebung (.venv) ==="
uv venv .venv --python 3.12
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"

Write-Host "=== 3/4 Installiere PyTorch (CUDA) + Skynet Positivity ==="
uv pip install --python $VenvPython torch --index-url $CudaIndexUrl
uv pip install --python $VenvPython -e ".[train,cuda,mcp,dev]"

Write-Host "=== 4/4 Prüfe GPU & Datensätze ==="
& $VenvPython -c "import torch; print('CUDA verfügbar:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'keine')"
& $VenvPython -m skynet.cli validate data/seed_windows_mcp.jsonl --preview 2

if ($InstallWindowsMcp) {
    Write-Host "=== Prüfe CursorTouch/Windows-MCP via uvx ==="
    uvx windows-mcp --help | Select-Object -First 15
}

Write-Host "`nSetup abgeschlossen. Starte Training mit: .\scripts\train_round.ps1"
