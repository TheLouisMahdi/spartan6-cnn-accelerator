[CmdletBinding()]
param([switch]$CameraAssets, [switch]$ResearchTests, [switch]$Offline)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools\Windows.ps1')
if (-not (Test-Path $ProjectPython -PathType Leaf)) {
    if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) { throw 'Install Python 3.11 x64 with the Windows py launcher.' }
    Invoke-Checked py.exe @('-3.11','-m','venv',(Join-Path $PSScriptRoot 'RESULTS\runtime'))
}
$lock=Join-Path $PSScriptRoot 'PC\requirements-lock.txt'
$wheels=Join-Path $PSScriptRoot 'RESULTS\tools\wheels'
$install=@('-m','pip','install')
if (Test-Path -LiteralPath $lock -PathType Leaf) {
    $install+=@('--require-hashes','-r',$lock)
} else { $install+=@('-r',(Join-Path $PSScriptRoot 'PC\requirements.txt')) }
if ($Offline -or (Get-ChildItem -LiteralPath $wheels -Filter '*.whl' -ErrorAction SilentlyContinue)) {
    $install+=@('--no-index','--find-links',$wheels)
}
Invoke-Checked $ProjectPython $install
if ($ResearchTests) {
    Invoke-Checked $ProjectPython @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch==2.7.1+cpu')
}
Invoke-Checked $ProjectPython @('-m','pip','check')
Invoke-Project 'tools\check_assets.py' @()
if ($CameraAssets) {
    $target = Join-Path $PSScriptRoot 'RESULTS\models\face_landmarker.task'
    if (-not (Test-Path $target -PathType Leaf)) {
        if ($Offline) { throw 'Offline camera model missing: RESULTS\models\face_landmarker.task' }
        $temporary = "$target.download"
        $download = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
        try {
            Invoke-WebRequest -UseBasicParsing -TimeoutSec 120 -Uri $download -OutFile $temporary
            if ((Get-Item $temporary).Length -lt 1000) { throw 'Face Landmarker response was incomplete.' }
            Move-Item -LiteralPath $temporary -Destination $target
        } finally {
            if (Test-Path $temporary) { Remove-Item -LiteralPath $temporary }
        }
    }
    Get-FileHash -Algorithm SHA256 -LiteralPath $target
}
