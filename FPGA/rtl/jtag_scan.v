module jtag_scan(
    input wire drck, capture, shift, update, selected, tdi,
    output wire tdo,
    input wire clk, load_enable, input wire [11:0] load_address, output reg [7:0] load_data,
    input wire [279:0] reply, input wire ack,
    output reg request=0, output reg [31:0] sequence_id=0, frame_id=0, output reg [7:0] eye_side=0,
    output reg [15:0] pixel_crc=16'hffff);
    `include "rtl/crc16_function.vh"
    (* ram_style="block" *) reg [7:0] staging [0:4095];
    reg [279:0] reply_shift=0;
    reg [6:0] in_shift=0;
    reg [2:0] bit_index=0;
    reg [11:0] position=0;
    reg [15:0] crc=16'hffff;
    reg [7:0] crc_low=0;
    reg upload=0, intact=0;
    reg write_enable=0;
    reg [11:0] write_address=0;
    reg [7:0] write_data=0;
    (* ASYNC_REG="TRUE" *) reg [1:0] ack_sync=0;
    wire [7:0] octet={tdi,in_shift};
    wire [11:0] pixel_address=position-12'd10;
    assign tdo=reply_shift[0];

    always @(posedge drck) begin
        ack_sync<={ack_sync[0],ack};
        write_enable<=0;
        if (write_enable) staging[write_address]<=write_data;
        if (capture) begin
            reply_shift<=reply;
            bit_index<=0;
            position<=0;
            upload<=0;
            intact<=0;
            crc<=16'hffff;
        end else if (shift) begin
            reply_shift<={1'b0,reply_shift[279:1]};
            in_shift<={tdi,in_shift[6:1]};
            bit_index<=bit_index+1'b1;
            if (bit_index==7) begin
                if (position==0) begin
                    upload<=octet==8'ha6 && ack_sync[1]==request;
                    if (octet==8'ha6 && ack_sync[1]==request) pixel_crc<=16'hffff;
                end
                if (position<=3084) position<=position+1'b1;
                if (position<3082)
                    crc<=crc16_byte(crc,octet);
                if (upload) begin
                    case (position)
                        1: sequence_id[7:0]<=octet;
                        2: sequence_id[15:8]<=octet;
                        3: sequence_id[23:16]<=octet;
                        4: sequence_id[31:24]<=octet;
                        5: frame_id[7:0]<=octet;
                        6: frame_id[15:8]<=octet;
                        7: frame_id[23:16]<=octet;
                        8: frame_id[31:24]<=octet;
                        9: eye_side<=octet;
                        3082: crc_low<=octet;
                        3083: intact<={octet,crc_low}==crc && eye_side<2;
                        default: if (position>=10 && position<3082) begin
                            write_address<=pixel_address;
                            write_data<=octet;
                            write_enable<=1;
                            pixel_crc<=crc16_byte(pixel_crc,octet);
                        end
                    endcase
                end
            end
        end
    end
    always @(posedge update)
        if (selected && intact && position==3084 && bit_index==0) request<=~request;
    always @(posedge clk)
        if (load_enable) load_data<=staging[load_address];
endmodule
