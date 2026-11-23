# XMD 14.7, big-endian MicroBlaze ABI. The Python driver resolves ELF symbols.
connect mb sim -memsize 17
set block 10000
for {set eye 0} {$eye < 4} {incr eye} {
    dow $env(MB_ELF)
    rwr r1 $env(MB_STACK)
    rwr r2 $env(MB_SDA2)
    rwr r13 $env(MB_SDA)
    rwr r5 [expr {$env(MB_CROPS) + 3072 * $eye}]
    rwr r6 $env(MB_SCORES)
    # MicroBlaze rtsd r15,8 completes the call and its delay slot.
    rwr r15 [expr {$env(MB_DONE) - 8}]
    rwr pc $env(MB_ENTRY)
    for {set n 0} {$n < 100000000} {incr n $block} {
        # stp uses the same xstep primitive, then rewrites MSR through a
        # signed Tcl conversion which fails when the carry bit is set.
        eval_xmd_cmd "xstep 0 $block"
        if {[eval_xmd_cmd "xrreg 0 pc"] == $env(MB_DONE)} {break}
    }
    if {$n == 100000000} {error "Kernel failed to return on eye $eye"}
    set scores {}
    foreach line [split [string trim [mrd $env(MB_SCORES) 2]] "\n"] {
        if {[scan $line "%x: %x" addr value] != 2} {error "Invalid score: $line"}
        lappend scores [expr {$value >= 0x80000000 ? $value - 0x100000000 : $value}]
    }
    # Omit the final interval and one initial debugger step. XMD can execute a
    # taken branch and its delay slot in one step, so the count is a lower bound.
    puts "MB_EYE $eye [expr {$n-1}] [lindex $scores 0] [lindex $scores 1]"
    flush stdout
}
exit
