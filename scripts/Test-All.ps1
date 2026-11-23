[CmdletBinding()]
param([string]$Icarus, [switch]$SoftwareOnly, [switch]$StreamOnly, [string]$Output)
$ErrorActionPreference = 'Stop'
if ($SoftwareOnly -and $StreamOnly) { throw 'Select only one suite restriction.' }
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not (Test-Path $ProjectPython -PathType Leaf)) { throw 'Run Setup-Windows.ps1 -ResearchTests first.' }
if (-not $Output) { $Output = Join-Path $ProjectRoot ('RESULTS\runs\tests-' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$Output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$old = $env:SPARTAN_IVERILOG
if ($Icarus) { $env:SPARTAN_IVERILOG = (Resolve-Path -LiteralPath $Icarus).Path }
Push-Location -LiteralPath $ProjectRoot
try {
    if ($SoftwareOnly) {
        Invoke-Checked $ProjectPython @('-B','-m','unittest','discover','-s','RESEARCH','-p','test_*.py')
    } else {
        if (-not $StreamOnly) { Invoke-Project 'PC\app.py' @('test-all') }
        Invoke-Project 'tools\simulate_stream.py' @('--output',$Output)
    }
} finally {
    Pop-Location
    $env:SPARTAN_IVERILOG = $old
}
