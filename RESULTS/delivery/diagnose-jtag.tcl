puts "CONNECT: [connect -url tcp:127.0.0.1:3121]"
puts "SCAN: [jtag targets]"
puts "PROPERTIES: [jtag targets -target-properties]"
if {[catch {jtag targets -set -filter {name == "xc6slx9"} -timeout 5} message]} {puts "SELECT ERROR: $message"} else {puts "SELECT OK"}
exit 0
