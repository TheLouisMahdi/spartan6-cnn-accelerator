$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
Invoke-Project 'tools\generate_report.py' $args
