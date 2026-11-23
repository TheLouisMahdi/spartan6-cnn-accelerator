`timescale 1ns/1ps
`include "wire_plan.vh"
module tb_stream_wire;
    parameter integer LANES=4, MEASURE_REPLY_BYTES=0;
    reg clk=0, rx=1;
    always #10 clk=~clk;
    wire tx, rx_valid, framing;
    wire [7:0] data;
    wire [3:0] led;
    wire [7:0] seg;
    wire [5:0] digit;
    stream_top #(.LANES(LANES)) dut(clk,rx,4'hf,tx,led,seg,digit);
    uart_rx #(50) observer(clk,dut.reset,tx,data,rx_valid,framing);
    reg [7:0] bytes[0:`INPUT_BYTES-1];
    reg [31:0] plan[0:`PLAN_STEPS-1];
    integer output_file,i,j,p=0,overlap=0, tx_overlap=0;
    integer steps;
    time request_start_ns=0, reply_byte_start_ns, reply_end_ns=0;
    integer reply_bytes=0;
    // The final high stop bit has no terminating pin edge. byte_busy drops
    // at its end; require all ten bit periods since the observed start edge.
    always @(negedge tx) if (MEASURE_REPLY_BYTES && request_start_ns!=0) begin
        reply_byte_start_ns=$time;
        @(negedge dut.byte_busy);
        if (tx!==1'b1 || $time-reply_byte_start_ns!=10000) begin
            $display("FAIL UART character duration"); $finish;
        end
        reply_bytes=reply_bytes+1;
        reply_end_ns=$time;
    end
    always @(posedge clk) begin
        if(framing) begin $display("FAIL board UART framing"); $finish; end
        if(rx_valid) $fwrite(output_file,"%02x\n",data);
        if(dut.core_busy && dut.byte_valid) overlap=overlap+1;
        if(dut.tx_busy && dut.byte_valid) tx_overlap=tx_overlap+1;
    end

    task send_byte;
        input [7:0] value;
        integer bit_index;
        begin
            rx=0; repeat(50) @(negedge clk);
            for(bit_index=0;bit_index<8;bit_index=bit_index+1)begin
                rx=value[bit_index]; repeat(50) @(negedge clk);
            end
            rx=1; repeat(50) @(negedge clk);
        end
    endtask

    initial begin
        $readmemh("wire_inputs.hex",bytes); $readmemh("wire_plan.hex",plan);
        output_file=$fopen("wire_outputs.hex","w");
        if(!output_file) begin $display("FAIL cannot open UART trace"); $finish; end
        repeat(1000) @(negedge clk);
        for(i=0;i<`PLAN_STEPS;i=i+1) begin
            steps=plan[i][30:0];
            if(plan[i]==32'hffffffff) begin
                force dut.reset=1; repeat(8) @(negedge clk);
                release dut.reset; repeat(1000) @(negedge clk);
            end else if(plan[i]==32'hfffffffe) begin

                force dut.control.running=1;
            end else if(plan[i]==32'hfffffffd) begin
                release dut.control.running;
            end else if(plan[i][31]) begin
                repeat(steps) @(negedge clk);
            end else begin
                if (MEASURE_REPLY_BYTES && i==`PLAN_STEPS-1) begin
                    if (dut.tx_busy || dut.byte_busy || tx!==1'b1 || rx!==1'b1) begin
                        $display("FAIL capability exchange incomplete before timed request"); $finish;
                    end
                    request_start_ns=$time;
                end
                for(j=0;j<steps;j=j+1) begin send_byte(bytes[p]); p=p+1; end
            end
        end
        repeat(280000) @(negedge clk);
        $fclose(output_file);
        if (MEASURE_REPLY_BYTES) begin
            if (reply_bytes!=MEASURE_REPLY_BYTES || reply_end_ns<=request_start_ns || p!=`INPUT_BYTES) begin
                $display("FAIL incomplete single-eye wire measurement"); $finish;
            end
            $display("LINK_NS start=%0d end=%0d bytes=%0d",request_start_ns,reply_end_ns,reply_bytes);
        end else if(!overlap || !tx_overlap || p!=`INPUT_BYTES) begin
            $display("FAIL overlap or input coverage %0d %0d %0d",overlap,tx_overlap,p);
            $finish;
        end
        $display("STREAM_WIRE_PASS overlap=%0d TX=%0d",overlap,tx_overlap);
        $finish;
    end

    initial begin
        repeat(50000000) @(negedge clk);
        $display("FAIL wire watchdog"); $finish;
    end
endmodule
