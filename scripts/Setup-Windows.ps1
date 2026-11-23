[CmdletBinding()]
param([switch]$CameraAssets, [switch]$ResearchTests, [switch]$Offline, [string]$ModelCache)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not (Test-Path $ProjectPython -PathType Leaf)) {
    if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) { throw 'Install Python 3.11 x64 with the Windows py launcher.' }
    Invoke-Checked py.exe @('-3.11','-m','venv',(Join-Path $ProjectRoot 'RESULTS\runtime'))
}
$lock=Join-Path $ProjectRoot 'PC\requirements-lock.txt'
$wheels=Join-Path $ProjectRoot 'RESULTS\tools\wheels'
$install=@('-m','pip','install')
if (Test-Path -LiteralPath $lock -PathType Leaf) {
    $install+=@('--require-hashes','-r',$lock)
} else { $install+=@('-r',(Join-Path $ProjectRoot 'PC\requirements.txt')) }
if ($Offline -or (Get-ChildItem -LiteralPath $wheels -Filter '*.whl' -ErrorAction SilentlyContinue)) {
    $install+=@('--no-index','--find-links',$wheels)
}
Invoke-Checked $ProjectPython $install
$armInstall = @('-m','pip','install','--require-hashes','-r',(Join-Path $ProjectRoot 'PC\requirements-arm.txt'))
if ($Offline) { $armInstall += @('--no-index','--find-links',$wheels) }
Invoke-Checked $ProjectPython $armInstall
if ($ResearchTests) {
    $torchInstall = @('-m','pip','install','torch==2.7.1+cpu')
    if ($Offline) { $torchInstall += @('--no-index','--find-links',$wheels) }
    else { $torchInstall += @('--index-url','https://download.pytorch.org/whl/cpu') }
    Invoke-Checked $ProjectPython $torchInstall
}
Invoke-Checked $ProjectPython @('-m','pip','check')
$inputOptions = @()
if ($Offline) { $inputOptions += '--offline' }
if ($ModelCache) { $inputOptions += @('--model-cache',$ModelCache) }
Invoke-Project 'tools\prepare_inputs.py' $inputOptions
Invoke-Project 'tools\check_assets.py' @()
if ($CameraAssets -or $ResearchTests) {
    $target = Join-Path $ProjectRoot 'RESULTS\models\face_landmarker.task'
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
