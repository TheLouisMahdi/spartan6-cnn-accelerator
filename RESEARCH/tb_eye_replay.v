`timescale 1ns/1ps
module tb_eye_replay;
    parameter LANES=8, BIAS_INCLUDES_ROUNDING=1, ACT_BITS=32, ACC_BITS=48, RESULT_BITS=32;
    reg clk=0, reset=1, start=0, write_enable=0;
    reg [11:0] address=0;
    reg [7:0] pixel=0;
    wire busy, done;
    wire signed [31:0] closed_score, open_score;
    wire [31:0] cycles, active;
    stream_cnn #(LANES,BIAS_INCLUDES_ROUNDING,ACT_BITS,ACC_BITS,RESULT_BITS)
        dut(clk,reset,start,write_enable,address,pixel,busy,done,closed_score,open_score,cycles,active);
    always #10 clk=~clk;
    integer fd, count, i, sample, elapsed;
    initial begin
        fd=$fopen("eyes.bin","rb");
        if (!fd || !$value$plusargs("eyes=%d",count)) $finish;
        repeat(4) @(negedge clk);
        reset=0;
        for (sample=0; sample<count; sample=sample+1) begin
            for (i=0; i<3072; i=i+1) begin
                pixel=$fgetc(fd);
                write_enable=1;
                address=i;
                @(negedge clk);
            end
            write_enable=0;
            start=1;
            @(negedge clk);
            start=0;
            elapsed=0;
            while (!done && elapsed<250000) begin
                @(negedge clk);
                elapsed=elapsed+1;
            end
            if (!done) $finish;
            $display("EYE %0d %0d %0d %0d",sample,open_score,closed_score,cycles);
        end
        $fclose(fd);
        $display("REPLAY_PASS");
        $finish;
    end
endmodule
