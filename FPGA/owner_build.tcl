# ISE 14.7. Run inside the isolated output tree built by windows_fpga.py.
source variant.tcl
project new $top.xise
project set family Spartan6
project set device xc6slx9
project set package ftg256
project set speed -2
project set top_level_module_type HDL
project set synthesis_tool {XST (VHDL/Verilog)}
project set {Preferred Language} Verilog
foreach source $sources {xfile add rtl/$source.v}
foreach source $roms {xfile add generated/$source}
xfile add board_pins.ucf
project set top $top
if {$top eq "jtag_top"} {
    # Reopen the new project so ISE persists properties for the selected top.
    project save
    project close
    project open $top.xise
    project set {Enable BitStream Compression} true -process {Generate Programming File}
}
project set {Unused IOB Pins} Float -process {Generate Programming File}
project set {FPGA Start-Up Clock} {JTAG Clock} -process {Generate Programming File}
project set {UserID Code (8 Digit Hexadecimal)} 41454545 -process {Generate Programming File}
project save
foreach step {{Check Syntax} {Synthesize - XST} {Implement Design} {Generate Programming File}} {
    puts "STEP: $step"
    if {![process run $step]} {project close; error "ISE failed $step"}
}
project close
