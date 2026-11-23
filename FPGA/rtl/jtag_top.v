module jtag_top #(parameter integer LANES=8, parameter integer BIAS_INCLUDES_ROUNDING=0,
    parameter integer ACT_BITS=32, ACC_BITS=48, RESULT_BITS=32)(
    input wire clk, uart_rx_pin, input wire [3:0] key,
    output wire uart_tx_pin, output wire [3:0] led,
    output wire [7:0] seg, output wire [5:0] digit);
    `include "generated/omz_config.vh"
    `include "rtl/crc16_function.vh"
    wire tap_drck, capture, shift, update, selected, tdi, tdo;
    BSCAN_SPARTAN6 #(.JTAG_CHAIN(1)) bscan(
        .DRCK(tap_drck),.CAPTURE(capture),.SHIFT(shift),.UPDATE(update),.SEL(selected),
        .TDI(tdi),.TDO(tdo),.RESET(),.RUNTEST(),.TCK(),.TMS());

    reg [7:0] startup=8'hff;
    always @(posedge clk) if (startup!=0) startup<=startup-1'b1;
    wire reset=startup!=0;
    localparam BOOT=0, IDLE=1, LOAD=2, START=3, RUN=4, CHECKSUM=5, VERIFY=6;
    reg [2:0] state=BOOT;
    wire request;
    (* ASYNC_REG="TRUE" *) reg [1:0] request_sync=0;
    reg ack=0;
    wire [31:0] sequence_id, frame_id;
    wire [7:0] eye_side;
    reg [11:0] read_address=0, write_address=0;
    wire [7:0] staged_data;
    wire [15:0] pixel_crc;
    reg [279:0] reply=0;
    jtag_scan scan(tap_drck,capture,shift,update,selected,tdi,tdo,
        clk,state==LOAD,read_address,staged_data,reply,ack,request,sequence_id,frame_id,eye_side,pixel_crc);

    reg load_we=0, core_start=0;
    wire core_busy, core_done;
    wire signed [31:0] native0, native1;
    wire [31:0] cycles, active;
    stream_cnn #(LANES,BIAS_INCLUDES_ROUNDING,ACT_BITS,ACC_BITS,RESULT_BITS)
        cnn(clk,reset,core_start,load_we,write_address,staged_data,
            core_busy,core_done,native0,native1,cycles,active);

    reg [263:0] payload=0, crc_bytes=0;
    reg [5:0] crc_position=0;
    reg [15:0] crc=16'hffff;
    reg [15:0] load_crc=16'hffff;
    wire [15:0] next_crc=crc16_byte(crc,crc_bytes[7:0]);
    wire [15:0] next_load_crc=crc16_byte(load_crc,staged_data);
    wire [263:0] idle_packet={OMZ_FINGERPRINT,200'd0,8'd8,8'd0,8'd1,8'hd3};
    wire [263:0] result_packet={OMZ_FINGERPRINT,active,cycles,native0,native1,
                               eye_side,frame_id,sequence_id,8'd8,8'd1,8'd1,8'hd3};
    wire [263:0] error_packet={OMZ_FINGERPRINT,64'd0,16'd0,pixel_crc,16'd0,next_load_crc,
                               eye_side,frame_id,sequence_id,8'd8,8'd2,8'd1,8'hd3};
    always @(posedge clk) begin
        request_sync<={request_sync[0],request};
        load_we<=state==LOAD;
        if (load_we) load_crc<=next_load_crc;
        write_address<=read_address;
        core_start<=state==START;
        if (!reset) case (state)
            BOOT: begin
                payload<=idle_packet;
                crc_bytes<=idle_packet;
                state<=CHECKSUM;
            end
            IDLE: if (request_sync[1]!=ack) begin
                read_address<=0;
                load_crc<=16'hffff;
                state<=LOAD;
            end
            LOAD: if (read_address==3071) state<=VERIFY;
                  else read_address<=read_address+1'b1;
            VERIFY: if (pixel_crc==next_load_crc) state<=START;
                    else begin
                        payload<=error_packet;
                        crc_bytes<=error_packet;
                        crc_position<=0;
                        crc<=16'hffff;
                        state<=CHECKSUM;
                    end
            START: state<=RUN;
            RUN: if (core_done) begin
                payload<=result_packet;
                crc_bytes<=result_packet;
                crc_position<=0;
                crc<=16'hffff;
                state<=CHECKSUM;
            end
            CHECKSUM: begin
                crc<=next_crc;
                crc_bytes<={8'd0,crc_bytes[263:8]};
                crc_position<=crc_position+1'b1;
                if (crc_position==32) begin
                    reply<={next_crc,payload};
                    ack<=request_sync[1];
                    state<=IDLE;
                end
            end
            default: state<=BOOT;
        endcase
    end
    assign uart_tx_pin=1'b1;
    assign led={core_busy,state!=IDLE,reply[23:16]==1,native0>native1};
    assign seg=8'hff;
    assign digit=6'h3f;
endmodule
