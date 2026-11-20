[CmdletBinding()]
param(
    [ValidateSet('All','Discover','Setup','Software','RTL','Build','Program','Benchmark','Report')]
    [string]$Stage='All',
    [string]$Port='COM26',
    [ValidateSet(4,8)][int]$Lanes=4,
    [string]$IseSettings='C:\Xilinx\14.7\ISE_DS\settings64.bat',
    [string]$Xsdb='C:\Xilinx\Vivado\2023.2\bin\xsdb.bat',
    [string]$Icarus,
    [int]$Threads=4,
    [int]$Iterations=10,
    [string]$BuildDirectory,
    [string]$BenchmarkDirectory,
    [string]$ReportDirectory
)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'tools\Windows.ps1')
if (-not $BuildDirectory) { $BuildDirectory=Join-Path $PSScriptRoot "RESULTS\build-p$Lanes" }
if (-not $BenchmarkDirectory) { $BenchmarkDirectory=Join-Path $PSScriptRoot "RESULTS\runs\bench-p$Lanes" }
if (-not $ReportDirectory) { $ReportDirectory=Join-Path $PSScriptRoot 'RESULTS\delivery\comparison' }
$evidence=Join-Path $PSScriptRoot 'RESULTS\delivery'
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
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
            Setup { & (Join-Path $PSScriptRoot 'Setup-Windows.ps1') -ResearchTests }
            Software { & (Join-Path $PSScriptRoot 'Test-All.ps1') -SoftwareOnly }
            RTL {
                $options=@{}
                if ($Icarus) { $options.Icarus=$Icarus }
                & (Join-Path $PSScriptRoot 'Test-All.ps1') @options
            }
            Build { & (Join-Path $PSScriptRoot 'Build-FPGA.ps1') -Lanes $Lanes -Output $BuildDirectory -IseSettings $IseSettings }
            Program { & (Join-Path $PSScriptRoot 'Program-FPGA.ps1') -BuildDirectory $BuildDirectory -Xsdb $Xsdb }
            Benchmark { Invoke-Project 'PC\accelerator_bench.py' @('--port',$Port,'--expect-lanes',"$Lanes",'--acceptance','--threads',"$Threads",'--iterations',"$Iterations",'--output',$BenchmarkDirectory) }
            Report { Invoke-Project 'tools\generate_report.py' @('--run',(Join-Path $BenchmarkDirectory 'report.json'),'--build',(Join-Path $BuildDirectory 'build.json'),'--output',$ReportDirectory) }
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
    $stages=if ($Stage -eq 'All') { @('Discover','Setup','Software','RTL','Build','Program','Benchmark','Report') } else { @($Stage) }
    foreach ($item in $stages) { Run-Stage $item }
} finally { Pop-Location }
