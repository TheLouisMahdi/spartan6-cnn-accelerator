[CmdletBinding()]
param(
    [ValidateSet('fpga','cpu')][string]$Backend='fpga',
    [int]$Camera=0,
    [string]$Port,
    [switch]$Reprogram,
    [switch]$Baseline,
    [ValidateSet('cortex-a9','native')][string]$Comparator='cortex-a9',
    [string]$PersonProfile,
    [switch]$NoAdjustment,
    [switch]$SplitEyes
)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
$previousDeployment=$env:SPARTAN_DEPLOYMENT
$activeFile=Join-Path $ProjectRoot 'RESULTS\personal\active-deployment.json'
$selectedBuild=Join-Path $ProjectRoot 'RESULTS\build-p4'
$personal=$false
if ($Baseline) { $env:SPARTAN_DEPLOYMENT=$null }
elseif (Test-Path -LiteralPath $activeFile -PathType Leaf) {
    $active=Get-Content -LiteralPath $activeFile -Raw | ConvertFrom-Json
    $selected=Join-Path $ProjectRoot $active.directory
    $sha=[System.Security.Cryptography.SHA256]::Create()
    $modelStream=[System.IO.File]::OpenRead((Join-Path $selected 'model.onnx'))
    try { $actual=([BitConverter]::ToString($sha.ComputeHash($modelStream))).Replace('-','').ToLowerInvariant() }
    finally { $modelStream.Dispose(); $sha.Dispose() }
    if ($actual -ne $active.model_sha256) { throw 'Active personal model SHA256 changed.' }
    $env:SPARTAN_DEPLOYMENT=$selected
    $selectedBuild=Join-Path $ProjectRoot $active.build_directory
    $personal=$true
    Write-Host "Personal model: $($active.model_sha256.Substring(0,8))"
}
if ($SplitEyes) {
    if (-not $personal -or $Backend -ne 'fpga' -or $Comparator -ne 'cortex-a9') { throw '-SplitEyes requires a personal model, FPGA and cortex-a9.' }
    $selectedBuild=Join-Path $ProjectRoot ('RESULTS/build-p8-bounded-'+$active.model_sha256.Substring(0,8))
    $splitBuild=Get-Content -LiteralPath (Join-Path $selectedBuild 'build.json') -Raw | ConvertFrom-Json
    if ($splitBuild.model_sha256 -ne $actual -or $splitBuild.lanes -ne 8 -or $splitBuild.status -ne 'PASS') { throw 'No matching P8 build.' }
}
if ($Backend -eq 'fpga' -and -not $Port) {
    $ports=@(Get-CimInstance Win32_SerialPort | Where-Object { $_.PNPDeviceID -match '^USB\\VID_10C4&PID_EA60\\' })
    if ($ports.Count -ne 1) { throw 'Connect the board UART, or select its COM port explicitly with -Port.' }
    $Port=$ports[0].DeviceID
}
if ($Reprogram) {
    if ($Backend -ne 'fpga') { throw '-Reprogram requires the FPGA backend.' }
    & (Join-Path $PSScriptRoot 'Program-FPGA.ps1') -BuildDirectory $selectedBuild
}
$output=Join-Path $ProjectRoot ('RESULTS\runs\webcam-'+$Backend+'-'+(Get-Date -Format 'yyyyMMdd-HHmmss')+'.csv')
$options=@($Backend,'--camera',"$Camera",'--batch','1','--wait-ms','0','--max-age-ms','250','--output',$output)
if ($Backend -eq 'fpga') {
    $options+=@('--port',$Port,'--compare-cpu','--threads','4')
    if ($Comparator -eq 'cortex-a9') {
        if (-not $personal) { throw 'Build and verify an ARM executable for the baseline model, or use -Comparator native.' }
        $armDirectory=Join-Path $ProjectRoot $active.arm_directory
        if (-not (Test-Path (Join-Path $armDirectory 'verification.json'))) { throw 'ARM validation missing. Run tools/verify_arm_baseline.py.' }
        $options+=@('--cpu-target','cortex-a9','--arm-directory',$armDirectory)
    }
}
else { $options+=@('--threads','4') }
if ($personal) { $options+='--square-roi' }
if ($SplitEyes) { $options+='--split-eyes' }
if ($personal -and -not $NoAdjustment) {
    if (-not $PersonProfile) { $PersonProfile=Join-Path $ProjectRoot $active.person_profile }
    $cameras=@(Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -in @('Camera','Image') })
    $cameraKey="camera-index-$Camera"
    if ($cameras.Count -eq 1) { $cameraKey=$cameras[0].PNPDeviceID }
    $options+=@('--adjustment-profile',$PersonProfile,'--camera-key',$cameraKey)
}
Write-Host "Live $Backend inference; camera $Camera; Q or Escape closes the preview."
Write-Host "Measured results: $output"
Push-Location -LiteralPath $ProjectRoot
try { Invoke-Project 'PC\accelerator_demo.py' $options } finally { Pop-Location; $env:SPARTAN_DEPLOYMENT=$previousDeployment }
