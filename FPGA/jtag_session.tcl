proc scan_reply {} {
    set zeros [binary format H* [string repeat 00 35]]
    set scan [jtag sequence]
    $scan drshift -state IDLE -capture -binary 280 $zeros
    set bytes [lindex [$scan run -binary] 0]
    $scan delete
    binary scan $bytes H* hex
    return $hex
}

proc ready {} {
    connect -url tcp:127.0.0.1:3121
    jtag targets -set -filter {name == "xc6slx9"} -timeout 5
    set devices {}
    foreach target [jtag targets -target-properties] {
        if {[dict exists $target is_fpga] && [dict get $target is_fpga]} {lappend devices $target}
    }
    if {[llength $devices]!=1 || [dict get [lindex $devices 0] idcode] ne "24001093" || [dict get [lindex $devices 0] irlen]!=6} {
        error {Expected one XC6SLX9}
    }
    jtag lock 10000
    set ::original [jtag frequency]
    set accepted 0
    foreach rate [jtag frequency -list] {
        if {$rate <= [lindex $::argv 0] && $rate>$accepted} {set accepted $rate}
    }
    if {$accepted==0} {error {No supported JTAG frequency}}
    jtag frequency $accepted
    set scan [jtag sequence]
    $scan irshift -state IDLE -integer 6 2
    $scan state IDLE 16
    $scan run
    $scan delete
    puts "READY [jtag frequency] [scan_reply]"
    flush stdout
}

proc exchange {hex} {
    if {[string length $hex]!=6168 || ![regexp {^[0-9a-f]+$} $hex]} {error {Expected one complete eye request}}
    set sequence [string range $hex 2 9]
    set begin [clock microseconds]
    set scan [jtag sequence]
    $scan drshift -state IDLE -binary 24672 [binary format H* $hex]
    $scan run
    $scan delete
    set uploaded [clock microseconds]
    while {[clock microseconds]-$begin<700000} {
        set reply [scan_reply]
        if {[string range $reply 0 7] in {d3010108 d3010208} && [string range $reply 8 15] eq $sequence} {
            set elapsed [expr {[clock microseconds]-$begin}]
            puts "EYE [expr {$uploaded-$begin}] $elapsed $reply"
            flush stdout
            return
        }
        after 1
    }
    error {Timed out waiting for a USER1 result. Check the JTAG bitstream and cable.}
}

proc sample_keys {} {
    set scan [jtag sequence]
    $scan irshift -state IDLE -integer 6 1
    $scan drshift -state IDLE -capture -tdi 0 612
    $scan irshift -state IDLE -integer 6 2
    set bytes [lindex [$scan run -binary] 0]
    $scan delete
    binary scan $bytes H* reply
    puts "KEYS $reply"
    flush stdout
}

if {[catch {
    ready
    while {[gets stdin line]>=0} {
        if {$line eq "CLOSE"} {break}
        if {$line eq "KEYS"} {
            sample_keys
        } else {
            exchange $line
        }
    }
} message]} {
    puts "ERROR $message"
    flush stdout
}
if {[info exists ::original]} {catch {jtag frequency $::original}}
catch {jtag unlock}
catch {disconnect}
