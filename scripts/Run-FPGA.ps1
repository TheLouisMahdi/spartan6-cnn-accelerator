$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\tools\Windows.ps1')
Invoke-Project 'PC\accelerator_demo.py' (@('fpga') + $args)
