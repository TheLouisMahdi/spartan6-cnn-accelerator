[CmdletBinding()]
param(
    [ValidateSet('fpga','cpu')][string]$Backend='fpga',
    [ValidateRange(0,255)][int]$Camera,
    [string]$Port,
    [ValidateSet('uart','jtag')][string]$Transport='uart',
    [ValidateSet(750000,1500000,3000000,6000000,12000000)][int]$JtagFrequency=12000000,
    [ValidateRange(1,4)][int]$Mode=4,
    [switch]$Reprogram,
    [switch]$Baseline,
    [ValidateSet('cortex-a9','native')][string]$Comparator,
    [string]$PersonProfile,
    [switch]$NoAdjustment,
    [switch]$SplitEyes,
    [switch]$Preview,
    [switch]$DevTools,
    [switch]$Standby,
    [switch]$CompareCpu,
    [string]$Output
)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
$previousDeployment=$env:SPARTAN_DEPLOYMENT
try {
    $cameraConfig=Join-Path $ProjectRoot 'config\camera.local.json'
    if (-not (Test-Path -LiteralPath $cameraConfig -PathType Leaf)) {
        $cameraConfig=Join-Path $ProjectRoot 'config\camera.json'
    }
    $cameraSource = if ($PSBoundParameters.ContainsKey('Camera')) { $Camera }
                    else { (Get-Content -LiteralPath $cameraConfig -Raw | ConvertFrom-Json).source }
    if ($cameraSource -is [string] -and $cameraSource -match '^(https?|rtsp)://') {
        $cameraArgs=@('--camera-url',$cameraSource)
        $cameraLabel='IP stream'
        $cameraKey='camera-url'
    } elseif (($cameraSource -is [int] -or $cameraSource -is [long]) -and $cameraSource -ge 0 -and $cameraSource -le 255) {
        $cameraArgs=@('--camera',"$cameraSource")
        $cameraLabel="device $cameraSource"
        $cameraKey="camera-index-$cameraSource"
    } else {
        throw "Set source in $cameraConfig to an integer camera index (0 to 255) or a direct HTTP, HTTPS or RTSP video URL."
    }
    if ($Standby) {
        if ($SplitEyes -or $Preview -or $DevTools -or $CompareCpu -or $Output) {
            throw '-Standby opens connections without inference, preview or recording.'
        }
        if (-not $Port -and -not $Reprogram -and $Transport -eq 'uart' -and -not $PSBoundParameters.ContainsKey('Backend')) {
            $Backend='cpu'
        }
    }
    if ($Standby -and $Backend -eq 'cpu') {
        if ($Port -or $Reprogram) { throw 'Board options require the FPGA backend.' }
        Write-Host "Camera $cameraLabel | standby | Ctrl+C releases the camera."
        Invoke-Project 'PC\accelerator_demo.py' (@('cpu','--standby')+$cameraArgs)
        return
    }
    $activeFile=Join-Path $ProjectRoot 'RESULTS\personal\active-deployment.json'
    $selectedBuild=Join-Path $ProjectRoot $(if ($Transport -eq 'jtag') {'RESULTS\build-p8-jtag'} else {'RESULTS\build-p8'})
    $personal=$false
    if ($Baseline) { $env:SPARTAN_DEPLOYMENT=$null }
    elseif (Test-Path -LiteralPath $activeFile -PathType Leaf) {
        $active=Get-Content -LiteralPath $activeFile -Raw | ConvertFrom-Json
        $selected=Join-Path $ProjectRoot $active.directory
        $actual=(Get-FileHash -LiteralPath (Join-Path $selected 'model.onnx') -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $active.model_sha256) { throw 'Active personal model SHA256 changed.' }
        $env:SPARTAN_DEPLOYMENT=$selected
        $selectedBuild=Join-Path $ProjectRoot $active.build_directory
        $personal=$true
        Write-Host "Personal model: $($active.model_sha256.Substring(0,8))"
    }
    if (-not $Comparator) { $Comparator = if ($personal) { 'cortex-a9' } else { 'native' } }
    if ($SplitEyes -and $Backend -ne 'fpga') { throw '-SplitEyes requires the FPGA backend.' }
    if ($SplitEyes -and $Comparator -eq 'cortex-a9') {
        if (-not $personal) { throw 'Select a verified personal Cortex-A9 build or use -Comparator native.' }
        $selectedBuild=Join-Path $ProjectRoot ('RESULTS/build-p8-bounded-'+$active.model_sha256.Substring(0,8))
        $splitBuild=Get-Content -LiteralPath (Join-Path $selectedBuild 'build.json') -Raw | ConvertFrom-Json
        if ($splitBuild.model_sha256 -ne $actual -or $splitBuild.lanes -ne 8 -or $splitBuild.status -ne 'PASS') { throw 'No matching P8 build.' }
    }
    if ($Backend -eq 'fpga' -and $Transport -eq 'uart' -and -not $Port) {
        $ports=@(Get-CimInstance Win32_SerialPort | Where-Object { $_.PNPDeviceID -match '^USB\\VID_10C4&PID_EA60\\' })
        if ($ports.Count -ne 1) { throw 'Connect the board UART, or select its COM port explicitly with -Port.' }
        $Port=$ports[0].DeviceID
    }
    if ($Transport -eq 'jtag' -and ($Backend -ne 'fpga' -or $Port -or $personal)) {
        throw 'JTAG requires the baseline FPGA model and no COM port.'
    }
    $boardArgs = if ($Transport -eq 'jtag') { @('--transport','jtag','--jtag-frequency',"$JtagFrequency",'--mode',"$Mode") }
                 elseif ($Backend -eq 'fpga') { @('--port',$Port) }
    if ($Reprogram) {
        if ($Backend -ne 'fpga') { throw '-Reprogram requires the FPGA backend.' }
        & (Join-Path $PSScriptRoot 'Program-FPGA.ps1') -BuildDirectory $selectedBuild
    }
    if ($Standby) {
        Write-Host "Camera $cameraLabel and FPGA $Transport | standby | Ctrl+C releases both."
        Invoke-Project 'PC\accelerator_demo.py' (@('fpga','--standby')+$boardArgs+$cameraArgs)
        return
    }
    $options=@($Backend)+$cameraArgs+@('--batch','1','--wait-ms','0','--max-age-ms','250','--threads','4')
    if ($DevTools) { $options+='--dev-tools' }
    elseif (-not $Preview) { $options+='--headless' }
    if ($Output) {
        $outputPath=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
        $options+=@('--output',$outputPath)
    } else { $options+='--no-log' }
    if ($Backend -eq 'fpga') {
        $options+=$boardArgs
        if ($CompareCpu -or ($Comparator -eq 'cortex-a9' -and -not $SplitEyes)) { $options+='--compare-cpu' }
        if ($Comparator -eq 'cortex-a9') {
            if (-not $personal) { throw 'Build and verify an ARM executable for the baseline model, or use -Comparator native.' }
            $armDirectory=Join-Path $ProjectRoot $active.arm_directory
            if (-not (Test-Path (Join-Path $armDirectory 'verification.json'))) { throw 'ARM validation missing. Run tools/verify_arm_baseline.py.' }
            $options+=@('--cpu-target','cortex-a9','--arm-directory',$armDirectory)
        }
    }
    if ($personal) { $options+='--square-roi' }
    if ($SplitEyes) { $options+='--split-eyes' }
    if ($personal -and -not $NoAdjustment) {
        if (-not $PersonProfile) { $PersonProfile=Join-Path $ProjectRoot $active.person_profile }
        if ($cameraKey -ne 'camera-url') {
            $cameras=@(Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -in @('Camera','Image') })
            if ($cameras.Count -eq 1) { $cameraKey=$cameras[0].PNPDeviceID }
        }
        $options+=@('--adjustment-profile',$PersonProfile,'--camera-key',$cameraKey)
    }
    Write-Host "Live $Backend | camera $cameraLabel | Ctrl+C stops capture."
    Push-Location -LiteralPath $ProjectRoot
    try { Invoke-Project 'PC\accelerator_demo.py' $options } finally { Pop-Location }
} finally {
    $env:SPARTAN_DEPLOYMENT=$previousDeployment
}
