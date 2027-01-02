<#
.SYNOPSIS
    Führt eine vollständige Positivitäts-Trainingsrunde aus
    (Standard: Qwen/Qwen2.5-7B-Instruct für Windows-MCP + 4-Domänen-Horizon-Scanning in bf16):
    1) Validiert alle Trainingsdaten (Anti-Bloat / Anti-Hype / Evidenz-Grounding / MCP-Schemas)
    2) Lädt das Basismodell bei Bedarf automatisch nach .\models\ herunter
    3) Trainiert per korrektivem Token-Span-SFT + LoRA
    4) Mergt Adapter verlustfrei zurück in die Basisgewichte (0 Parameter-Bloat)
    5) Bewertet das gemergte Modell objektiv (Windows-MCP + Horizon Scanning)
    6) Vergleicht den Fortschritt direkt gegen das Originalmodell (cached Baseline + HTML/MD/JSON-Report)
#>
param(
    [string]$Config = "configs/qwen25_7b_horizon_rtx.yaml",
    [string]$EvalMcpFile = "data/eval_windows_mcp.jsonl",
    [string]$EvalHorizonFile = "data/eval_horizon_scanning.jsonl",
    [string]$OriginalModel = "",
    [switch]$SkipEval,
    [switch]$SkipCompare
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

# Windows PowerShell 5.1 treats any stderr output from native executables (such as
# transformers deprecation warnings or tqdm progress bars) as a terminating error when
# $ErrorActionPreference is "Stop". Run native tools with "Continue" and check $LASTEXITCODE.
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

function Invoke-Capture {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$Arguments = @()
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $Executable @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        throw "Befehl fehlgeschlagen (Exit-Code $exitCode): $Executable $($Arguments -join ' ')"
    }
    return (($output | Out-String).Trim())
}

$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtuelle Umgebung nicht gefunden. Bitte zuerst .\scripts\setup_windows.ps1 ausführen."
}

Write-Host "=== Schritt 1: Datensatz-Validierung (Windows-MCP + Horizon Scanning) ==="
Invoke-Checked $VenvPython @("-m", "skynet.cli", "validate", "data/seed_windows_mcp.jsonl", "data/seed_horizon_scanning.jsonl", "--preview", "2")

$BaseModel = Invoke-Capture $VenvPython @("-c", "import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['base_model'])", $Config)
$ShortName = ($BaseModel -split "/")[-1]
$LocalModelDir = Join-Path (Join-Path $PSScriptRoot "..\models") $ShortName
if (-not (Test-Path (Join-Path $BaseModel "config.json")) -and -not (Test-Path (Join-Path $LocalModelDir "config.json"))) {
    Write-Host "`n=== Schritt 2: Lade Basismodell ($BaseModel) nach $LocalModelDir ==="
    Invoke-Checked $VenvPython @("-m", "skynet.cli", "download", "--model", $BaseModel, "--output", $LocalModelDir)
}

Write-Host "`n=== Schritt 3: Positivitäts-Training + Zero-Bloat LoRA-Merge ==="
Invoke-Checked $VenvPython @("-m", "skynet.cli", "train", "--config", $Config)

if (-not $SkipEval) {
    $MergedDir = Invoke-Capture $VenvPython @("-c", "import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['merged_output_dir'])", $Config)
    Write-Host "`n=== Schritt 4a: Objektive Evaluation — Windows-MCP ($MergedDir) ==="
    Invoke-Checked $VenvPython @("-m", "skynet.cli", "eval", "--model", $MergedDir, "--eval-file", $EvalMcpFile, "--report-out", "$MergedDir/eval_mcp_report.json")

    Write-Host "`n=== Schritt 4b: Objektive Evaluation — Horizon Scanning ($MergedDir) ==="
    Invoke-Checked $VenvPython @("-m", "skynet.cli", "eval-horizon", "--model", $MergedDir, "--eval-file", $EvalHorizonFile, "--report-out", "$MergedDir/eval_horizon_report.json")

    if (-not $SkipCompare) {
        Write-Host "`n=== Schritt 4c: Fortschrittsvergleich (Originalmodell vs. $MergedDir) ==="
        $CompareArgs = @(
            "-m", "skynet.cli", "compare",
            "--candidate", $MergedDir,
            "--eval-mcp-file", $EvalMcpFile,
            "--eval-horizon-file", $EvalHorizonFile
        )
        if ($OriginalModel -ne "") {
            $CompareArgs += @("--baseline", $OriginalModel)
        }
        Invoke-Checked $VenvPython $CompareArgs
    }
}
