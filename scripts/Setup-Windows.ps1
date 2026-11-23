[CmdletBinding()]
param([switch]$CameraAssets, [switch]$ArmBaseline, [switch]$Offline, [string]$ModelCache)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not (Test-Path $ProjectPython -PathType Leaf)) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    $versionArgs = @('-3.11')
    if (-not $launcher) {
        $launcher = Get-Command python.exe -ErrorAction SilentlyContinue
        $versionArgs = @()
    }
    if (-not $launcher) { throw 'Python 3.11 x64 is required.' }
    & $launcher.Source @versionArgs -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11) or sys.maxsize <= 2**32)'
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 x64 is required.' }
    Invoke-Checked $launcher.Source ($versionArgs + @('-m','venv',(Join-Path $ProjectRoot 'RESULTS\runtime')))
}
$lock = if ($CameraAssets) { 'requirements-camera.txt' } else { 'requirements-lock.txt' }
$wheels=Join-Path $ProjectRoot 'RESULTS\tools\wheels'
$install=@('-m','pip','install','--require-hashes','-r',(Join-Path $ProjectRoot "PC\$lock"))
if ($ArmBaseline) {
    $install+=@('-r',(Join-Path $ProjectRoot 'PC\requirements-arm.txt'))
}
if ($Offline) { $install+='--no-index' }
if (Test-Path $wheels -PathType Container) { $install+=@('--find-links',$wheels) }
Invoke-Checked $ProjectPython $install
Invoke-Checked $ProjectPython @('-m','pip','check')
$inputOptions = @()
if ($Offline) { $inputOptions += '--offline' }
if ($ModelCache) { $inputOptions += @('--model-cache',$ModelCache) }
Invoke-Project 'tools\prepare_inputs.py' $inputOptions
Invoke-Project 'tools\check_assets.py' @()
if ($CameraAssets) {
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
