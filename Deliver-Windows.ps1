[CmdletBinding()]
param(
    [ValidateSet('All','Discover','Setup','Software','RTL','Build','Program','Benchmark','Report','Package')]
    [string]$Stage='All',
    [string]$Port,
    [ValidateSet(4,8)][int]$Lanes=4,
    [string]$IseSettings='C:\Xilinx\14.7\ISE_DS\settings64.bat',
    [string]$Xsdb='C:\Xilinx\Vivado\2023.2\bin\xsdb.bat',
    [string]$Icarus,
    [int]$Threads=4,
    [int]$Iterations=10,
    [int]$Warmup=3,
    [string]$BuildDirectory,
    [string]$BenchmarkDirectory,
    [string]$ReportDirectory,
    [string]$OutputZip
)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'tools\Windows.ps1')
if (-not $BuildDirectory) { $BuildDirectory=Join-Path $PSScriptRoot "RESULTS\build-p$Lanes" }
if (-not $BenchmarkDirectory) { $BenchmarkDirectory=Join-Path $PSScriptRoot "RESULTS\runs\bench-p$Lanes" }
if (-not $ReportDirectory) { $ReportDirectory=Join-Path $PSScriptRoot 'RESULTS\delivery\comparison' }
if (-not $OutputZip) { $OutputZip=Join-Path $PSScriptRoot 'dist\Spartan6-CNN-Windows.zip' }
$evidence=Join-Path $PSScriptRoot 'RESULTS\delivery'
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
if (-not $Port) {
    $ports=@(Get-CimInstance Win32_SerialPort | Where-Object { $_.PNPDeviceID -match '^USB\\VID_10C4&PID_EA60\\' })
    if ($ports.Count -eq 1) { $Port=$ports[0].DeviceID }
    elseif ($Stage -in @('All','Benchmark')) { throw 'Select the verified board UART with -Port; automatic selection requires exactly one CP210x.' }
}
function Ensure-HwServer {
    if (Get-NetTCPConnection -LocalPort 3121 -State Listen -ErrorAction SilentlyContinue) { return }
    $server=Join-Path (Split-Path -Parent $Xsdb) 'hw_server.bat'
    if (-not (Test-Path -LiteralPath $server -PathType Leaf)) { throw "Missing hw_server: $server" }
    Start-Process -FilePath $server -ArgumentList '-s','tcp:127.0.0.1:3121' -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $evidence 'hw-server.log') `
        -RedirectStandardError (Join-Path $evidence 'hw-server.stderr.log') | Out-Null
    $deadline=[DateTime]::UtcNow.AddSeconds(15)
    do {
        if (Get-NetTCPConnection -LocalPort 3121 -State Listen -ErrorAction SilentlyContinue) { return }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $deadline)
    throw 'hw_server did not listen on local port 3121; inspect its delivery logs.'
}
function Run-Stage([string]$Name) {
    $record=[ordered]@{stage=$Name; started_utc=[DateTime]::UtcNow.ToString('o'); status='FAIL'}
    try {
        switch ($Name) {
            Discover {
                [ordered]@{
                    captured_utc=[DateTime]::UtcNow.ToString('o')
                    serial=@(Get-CimInstance Win32_SerialPort | Select-Object DeviceID,Name,PNPDeviceID)
                    usb=@(Get-CimInstance Win32_PnPEntity | Where-Object { $_.Name -match 'Xilinx|Digilent|CP210|JTAG' } | Select-Object Name,PNPDeviceID,Status)
                    cpu=Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors
                    selected_uart=$Port
                    ise_settings=$IseSettings
                    xsdb=$Xsdb
                } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidence 'hardware.json') -Encoding UTF8
            }
            Setup { & (Join-Path $PSScriptRoot 'Setup-Windows.ps1') -CameraAssets }
            Software { & (Join-Path $PSScriptRoot 'Test-All.ps1') -SoftwareOnly }
            RTL {
                $options=@{}
                if ($Icarus) { $options.Icarus=$Icarus }
                & (Join-Path $PSScriptRoot 'Test-All.ps1') @options
            }
            Build { & (Join-Path $PSScriptRoot 'Build-FPGA.ps1') -Lanes $Lanes -Output $BuildDirectory -IseSettings $IseSettings }
            Program { Ensure-HwServer; & (Join-Path $PSScriptRoot 'Program-FPGA.ps1') -BuildDirectory $BuildDirectory -Xsdb $Xsdb }
            Benchmark { Invoke-Project 'PC\accelerator_bench.py' @('--port',$Port,'--expect-lanes',"$Lanes",'--acceptance','--threads',"$Threads",'--iterations',"$Iterations",'--warmup',"$Warmup",'--output',$BenchmarkDirectory) }
            Report { Invoke-Project 'tools\generate_report.py' @('--run',(Join-Path $BenchmarkDirectory 'report.json'),'--build',(Join-Path $BuildDirectory 'build.json'),'--output',$ReportDirectory) }
            Package { Invoke-Project 'tools\package_delivery.py' @('--output',$OutputZip,'--build',$BuildDirectory,'--benchmark',$BenchmarkDirectory) }
        }
        $record.status='PASS'
    } catch {
        $record.error=$_.Exception.Message
        throw
    } finally {
        $record.finished_utc=[DateTime]::UtcNow.ToString('o')
        $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $evidence ("stage-"+$Name.ToLower()+'.json')) -Encoding UTF8
    }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $stages=if ($Stage -eq 'All') { @('Discover','Setup','RTL','Build','Program','Benchmark','Report','Package') } else { @($Stage) }
    foreach ($item in $stages) { Run-Stage $item }
} finally { Pop-Location }
