$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ProjectPython = Join-Path $ProjectRoot 'RESULTS\runtime\Scripts\python.exe'

function Invoke-Checked {
    param([string]$Program, [string[]]$CommandArgs)
    & $Program @CommandArgs
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE." }
}

function Invoke-Project {
    param([string]$Entry, [string[]]$CommandArgs)
    if (-not (Test-Path $ProjectPython -PathType Leaf)) { throw 'Project Python is missing. Run Setup-Windows.ps1 first.' }
    $programArgs = @('-B',(Join-Path $ProjectRoot $Entry)) + $CommandArgs
    Invoke-Checked $ProjectPython $programArgs
}
