[CmdletBinding()]
param([ValidateSet(4,8)][int]$Lanes=8, [string]$Output, [string]$IseSettings,
      [ValidateSet('uart','jtag')][string]$Transport='uart')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
if (-not $Output) {
    $suffix = if ($Transport -eq 'jtag') { '-jtag' } else { '' }
    $Output = Join-Path $ProjectRoot "RESULTS\build-p$Lanes$suffix"
}
$commandArgs = @('build','--lanes',"$Lanes",'--output',$Output,'--transport',$Transport)
if ($IseSettings) { $commandArgs += @('--ise-settings',$IseSettings) }
Invoke-Project 'tools\windows_fpga.py' $commandArgs
