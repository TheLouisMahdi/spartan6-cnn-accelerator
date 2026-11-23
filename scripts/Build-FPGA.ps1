[CmdletBinding()]
param([ValidateSet(1,2,4,8)][int]$Lanes=4, [string]$Output, [string]$IseSettings)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not $Output) { $Output = Join-Path $ProjectRoot "RESULTS\build-p$Lanes" }
$commandArgs = @('build','--lanes',"$Lanes",'--output',$Output)
if ($IseSettings) { $commandArgs += @('--ise-settings',$IseSettings) }
Invoke-Project 'tools\windows_fpga.py' $commandArgs
