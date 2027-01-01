<#
.SYNOPSIS
    Vergleicht objektiv den Trainingsfortschritt zwischen dem Originalmodell
    und der neuesten trainierten Modellversion in .\outputs\*\merged.
    Erstellt Terminal-Übersicht + Markdown-, JSON- und HTML-Vergleichsreport
    inkl. Side-by-Side-Ausgabevergleich und Runden-Verlauf.
#>
param(
    [string]$Baseline = "",
    [string]$Candidate = "",
    [ValidateSet("both", "mcp", "horizon")]
    [string]$Suite = "both",
    [switch]$ForceEval,
    [switch]$ReportsOnly,
    [switch]$OpenHtml
)

$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtuelle Umgebung nicht gefunden. Bitte zuerst .\scripts\setup_windows.ps1 ausführen."
}

$ArgsList = @("-m", "skynet.cli", "compare", "--suite", $Suite)
if ($Baseline -ne "") { $ArgsList += @("--baseline", $Baseline) }
if ($Candidate -ne "") { $ArgsList += @("--candidate", $Candidate) }
if ($ForceEval) { $ArgsList += "--force-eval" }
if ($ReportsOnly) { $ArgsList += "--reports-only" }

& $VenvPython @ArgsList

if ($OpenHtml) {
    $TargetDir = $Candidate
    if ($TargetDir -eq "") {
        $TargetDir = & $VenvPython -c "from skynet.eval.compare import discover_latest_merged_model; p = discover_latest_merged_model('outputs'); print(p if p else '')"
    }
    if ($TargetDir -ne "") {
        $HtmlReport = Join-Path $TargetDir "comparison_report.html"
        if (Test-Path $HtmlReport) {
            Start-Process $HtmlReport
        }
    }
}
