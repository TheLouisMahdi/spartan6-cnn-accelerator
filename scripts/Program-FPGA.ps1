[CmdletBinding()]
param([string]$BuildDirectory, [string]$Xsdb='C:\Xilinx\Vivado\2023.2\bin\xsdb.bat')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $ProjectRoot 'RESULTS\build-p4' }
$commandArgs = @('program','--output',$BuildDirectory)
if ($Xsdb) { $commandArgs += @('--xsdb',$Xsdb) }
$evidence=Join-Path $ProjectRoot 'RESULTS/logs'
New-Item -ItemType Directory -Force -Path $evidence | Out-Null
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
Ensure-HwServer
Invoke-Project 'tools\windows_fpga.py' $commandArgs
