[CmdletBinding()]
param([string]$BuildDirectory, [string]$Xsdb)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools\Windows.ps1')
if (-not $BuildDirectory) { $BuildDirectory = Join-Path $PSScriptRoot 'RESULTS\build-p4' }
$commandArgs = @('program','--output',$BuildDirectory)
if ($Xsdb) { $commandArgs += @('--xsdb',$Xsdb) }
Invoke-Project 'tools\windows_fpga.py' $commandArgs
