$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
Invoke-Project 'PC\accelerator_bench.py' $args
