<#
.SYNOPSIS
    Richtet Skynet Positivity auf einem lokalen Windows-10/11-PC mit NVIDIA-GPU
    neben CursorTouch/Windows-MCP ein und lädt standardmäßig Qwen/Qwen2.5-7B-Instruct herunter.
#>
param(
    [string]$CudaIndexUrl = "https://download.pytorch.org/whl/cu124",
    [string]$Model = "Qwen/Qwen2.5-7B-Instruct",
    [switch]$SkipModelDownload,
    [switch]$InstallWindowsMcp
)

$ErrorActionPreference = "Stop"

Write-Host "=== 1/5 Prüfe Python & uv ==="
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installiere uv..."
    pip install --upgrade uv
}

Write-Host "=== 2/5 Erstelle virtuelle Umgebung (.venv) ==="
uv venv .venv --python 3.12
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"

Write-Host "=== 3/5 Installiere PyTorch (CUDA) + Skynet Positivity ==="
uv pip install --python $VenvPython torch --index-url $CudaIndexUrl
uv pip install --python $VenvPython -e ".[train,cuda,mcp,dev]"

Write-Host "=== 4/5 Prüfe GPU & Datensätze ==="
& $VenvPython -c "import torch; print('CUDA verfügbar:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'keine')"
& $VenvPython -m skynet.cli validate data/seed_windows_mcp.jsonl --preview 2

if (-not $SkipModelDownload) {
    Write-Host "`n=== 5/5 Lade Basismodell ($Model) nach .\models\ ==="
    & (Join-Path $PSScriptRoot "download_model.ps1") -Model $Model
} else {
    Write-Host "`n=== 5/5 Modell-Download übersprungen (-SkipModelDownload) ==="
}

if ($InstallWindowsMcp) {
    Write-Host "`n=== Prüfe CursorTouch/Windows-MCP via uvx ==="
    uvx windows-mcp --help | Select-Object -First 15
}

Write-Host "`nSetup abgeschlossen. Starte Training mit: .\scripts\train_round.ps1"
