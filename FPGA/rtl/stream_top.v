module stream_top #(parameter integer LANES=4, parameter integer BIAS_INCLUDES_ROUNDING=0,
    parameter integer ACT_BITS=32, ACC_BITS=48, RESULT_BITS=32)(
    input wire clk, uart_rx_pin, input wire [3:0] key,
    output wire uart_tx_pin, output wire [3:0] led,
    output wire [7:0] seg, output wire [5:0] digit);
    localparam integer CLOCK_HZ=50000000, BAUD=1000000;
    reg [7:0] startup=8'hff;
    always @(posedge clk) if(startup!=0) startup<=startup-1'b1;
    wire reset=startup!=0;
    wire [7:0] rx_byte, tx_byte, packet_kind, read_data, reply_kind, reply_data, input_data;
    wire byte_valid, framing_error, accept, valid, byte_start, byte_busy, tx_start, tx_done, tx_busy;
    wire [31:0] packet_sequence, rx_errors, reply_sequence, cycles, active, completed;
    wire [15:0] length;
    wire [10:0] read_address;
    wire [11:0] input_address;
    wire [5:0] reply_address, reply_length;
    wire core_start, core_done, input_we, fault, running, result_pulse, core_busy;
    wire signed [31:0] native0, native1;
    wire [3:0] key_pressed, key_pulse;
    reg [1:0] page=0;
    reg valid_result=0;
    always @(posedge clk) begin
        if(key_pulse[0]) page<=page+1'b1;
        if(key_pulse[1]) page<=page-1'b1;
        if(reset || fault || key_pulse[2]) valid_result<=0;
        else if(result_pulse) valid_result<=1;
    end
    uart_rx #(CLOCK_HZ/BAUD) rx(clk,reset,uart_rx_pin,rx_byte,byte_valid,framing_error);
    uart_tx #(CLOCK_HZ/BAUD) tx(clk,reset,byte_start,tx_byte,uart_tx_pin,byte_busy);
    packet_rx #(CLOCK_HZ) ingress(clk,reset,rx_byte,byte_valid,framing_error,
        accept,valid,packet_kind,packet_sequence,length,read_address,read_data,rx_errors);
    packet_tx egress(clk,reset,tx_start,reply_kind,reply_sequence,reply_length,
        reply_address,reply_data,byte_start,tx_byte,byte_busy,tx_busy,tx_done);
    stream_controller #(CLOCK_HZ,LANES) control(
        clk,reset,valid,byte_valid,packet_kind,packet_sequence,rx_errors,length,
        accept,read_address,read_data,tx_start,tx_done,reply_kind,reply_sequence,reply_length,
        reply_address,reply_data,input_we,input_address,input_data,core_start,core_done,
        native0,native1,cycles,active,fault,running,completed,result_pulse);
    stream_cnn #(LANES,BIAS_INCLUDES_ROUNDING,ACT_BITS,ACC_BITS,RESULT_BITS) cnn(clk,reset,core_start,input_we,input_address,input_data,
        core_busy,core_done,native0,native1,cycles,active);
    key_filter #(CLOCK_HZ) keys(clk,key,key_pressed,key_pulse);
    wire closed=native0>native1;
    board_display #(CLOCK_HZ) display(clk,page,key_pressed[3],valid_result,{4{closed}},
        completed[23:0],cycles[23:0],12'd0,seg,digit);
    assign led=key_pressed[3] ? 4'hf : {fault,running,valid_result,valid_result&&closed};
endmodule
