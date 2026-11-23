`timescale 1ns/1ps
module tb_stream_cnn;
    parameter integer LANES=4;
    parameter integer BIAS_INCLUDES_ROUNDING=0;
    parameter integer ACT_BITS=32, ACC_BITS=48, RESULT_BITS=32;
    localparam integer ACTIVE=LANES==4 ? 175940 : 108440;
    localparam integer SERVICE=LANES==4 ? 195397 : 122368;
    reg clk=0, reset=1, start=0, input_we=0;
    always #10 clk=~clk;
    reg [11:0] address=0;
    reg [7:0] input_data=0;
    wire busy, done;
    wire signed [31:0] native0,native1;
    wire [31:0] cycles, active;
    stream_cnn #(LANES,BIAS_INCLUDES_ROUNDING,ACT_BITS,ACC_BITS,RESULT_BITS) dut(clk,reset,start,input_we,address,input_data,busy,done,native0,native1,cycles,active);
    reg [7:0] inputs[0:4*3072-1];
    reg [31:0] expected[0:4*3772-1];
    integer n=0,i,t,layer_offset,checked=0,macs=0,j;
    reg checking=0;

    always @(posedge clk) if(checking && !reset) begin
        if(dut.write_output) begin
            layer_offset=dut.layer==0 ? 0 : dut.layer==1 ? 2250 : 2970;
            if(dut.write_value !== expected[n*3772+layer_offset+dut.write_address]) begin
                $display("FAIL P%0d layer=%0d address=%0d case=%0d", LANES,dut.layer,dut.write_address,n);
                $finish;
            end
            checked=checked+1;
        end
        if(dut.product_valid)
            for(j=0;j<LANES;j=j+1)
                if(dut.channel+j<dut.channels) macs=macs+1;
        if(dut.state==dut.ISSUE && dut.term>=3 && !dut.product_valid) begin
            $display("FAIL bubble in steady-state MAC"); $finish;
        end
    end

    task load;
        input integer index;
        begin
            for(i=0;i<3072;i=i+1) begin
                input_we=1; address=i; input_data=inputs[index*3072+i];
                @(negedge clk);
            end
            input_we=0;
        end
    endtask

    task launch;
        begin
            start=1; @(negedge clk); start=0;
        end
    endtask

    initial begin
        $readmemh("inputs.hex",inputs);
        $readmemh("expected.hex",expected);
        repeat(4) @(negedge clk); reset=0;
        load(0); launch;
        repeat(20) @(negedge clk);
        if(!dut.product_valid || !busy) begin $display("FAIL pipeline not filled"); $finish; end
        reset=1; repeat(2) @(negedge clk); reset=0;
        if(busy || done || dut.read_valid || dut.product_valid || dut.multiply_valid) begin
            $display("FAIL reset did not drain pipeline"); $finish;
        end
        for(n=0;n<4;n=n+1) begin
            load(n); checked=0; macs=0; checking=1; launch;

            repeat(37) @(negedge clk);
            input_we=1; start=1; address=3000; input_data=254; @(negedge clk);
            input_we=0; start=0;
            t=0; while(!done && t<750000) begin @(negedge clk); t=t+1;end
            checking=0;
            if(!done || busy || cycles!=SERVICE || active!=ACTIVE || checked!=3770 || macs!=647800 ||
                native0 !== expected[n*3772+3770] || native1 !== expected[n*3772+3771]) begin
                $display("FAIL logits or cycles P%0d case=%0d cycles=%0d active=%0d writes=%0d macs=%0d",
                    LANES,n,cycles,active,checked,macs);
                $finish;
            end
            $display("EYE %0d %0d %0d",n,native1,native0);
            @(negedge clk);
            if(done) begin $display("FAIL repeated done"); $finish; end
        end
        $display("STREAM_CNN_PASS P%0d cycles_per_eye=%0d active_cycles=%0d eyes=%0d macs_per_eye=%0d",LANES,cycles,active,n,macs);
        $finish;
    end
endmodule
