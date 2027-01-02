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
$env:PYTHONUTF8 = "1"

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$Arguments = @()
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Executable @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        throw "Befehl fehlgeschlagen (Exit-Code $exitCode): $Executable $($Arguments -join ' ')"
    }
}

Write-Host "=== 1/5 Prüfe Python & uv ==="
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installiere uv..."
    Invoke-Checked "pip" @("install", "--upgrade", "uv")
}

Write-Host "=== 2/5 Erstelle virtuelle Umgebung (.venv) ==="
Invoke-Checked "uv" @("venv", ".venv", "--python", "3.12")
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"

Write-Host "=== 3/5 Installiere PyTorch (CUDA) + Skynet Positivity ==="
Invoke-Checked "uv" @("pip", "install", "--python", $VenvPython, "torch", "--index-url", $CudaIndexUrl)
Invoke-Checked "uv" @("pip", "install", "--python", $VenvPython, "-e", ".[train,cuda,mcp,dev]")

Write-Host "=== 4/5 Prüfe GPU & Datensätze ==="
Invoke-Checked $VenvPython @("-c", "import torch; print('CUDA verfügbar:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'keine')")
Invoke-Checked $VenvPython @("-m", "skynet.cli", "validate", "data/seed_windows_mcp.jsonl", "--preview", "2")

if (-not $SkipModelDownload) {
    Write-Host "`n=== 5/5 Lade Basismodell ($Model) nach .\models\ ==="
    & (Join-Path $PSScriptRoot "download_model.ps1") -Model $Model
} else {
    Write-Host "`n=== 5/5 Modell-Download übersprungen (-SkipModelDownload) ==="
}

if ($InstallWindowsMcp) {
    Write-Host "`n=== Prüfe CursorTouch/Windows-MCP via uvx ==="
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        uvx windows-mcp --help | Select-Object -First 15
        $mcpExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($mcpExit -ne 0) {
        throw "Befehl fehlgeschlagen (Exit-Code $mcpExit): uvx windows-mcp --help"
    }
}

Write-Host "`nSetup abgeschlossen. Starte Training mit: .\scripts\train_round.ps1"
