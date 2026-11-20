// Version-2 eye stream in the existing CRC-protected UART envelope.
// One committed RX fragment, one active CNN eye and one independent TX reply.
module stream_controller #(parameter integer CLOCK_HZ=50000000, LANES=4)(
    input wire clk, reset,
    input wire packet_valid, byte_valid,
    input wire [7:0] packet_kind,
    input wire [31:0] packet_sequence, rx_errors,
    input wire [15:0] packet_length,
    output reg accept=0,
    output reg [10:0] read_address=0, input wire [7:0] read_data,
    output reg tx_start=0, input wire tx_done,
    output reg [7:0] reply_kind=0,
    output reg [31:0] reply_sequence=0,
    output reg [5:0] reply_length=0,
    input wire [5:0] reply_address, output wire [7:0] reply_data,
    output reg input_we=0, output reg [11:0] input_address=0,
    output reg [7:0] input_data=0,
    output reg core_start=0, input wire core_done,
    input wire signed [31:0] native0, native1,
    input wire [31:0] cycles, active_cycles,
    output reg fault=0, output reg running=0,
    output reg [31:0] completed=0, output reg result_pulse=0);
    `include "generated/omz_config.vh"
    localparam WAIT_PACKET=0, PRIME=1, COPY=2, LAUNCH=3;
    localparam [31:0] RATE=CLOCK_HZ;
    localparam [7:0] COUNT=LANES;
    reg [1:0] state=WAIT_PACKET;
    reg tx_pending=0, session=0, half_eye=0, second=0, ready=0;
    reg [10:0] position=0, final_byte=0;
    reg [31:0] ticks=0, first_at=0, service_at=0, finished_at=0, seen_errors=0;
    reg [31:0] expected=0, frame_id=0;
    reg [63:0] capture_ns=0;
    reg side=0;
    reg [7:0] reply[0:63];
    wire [2:0] timestamp_byte=position[2:0]-3'd4;
    wire [31:0] stalls=cycles-active_cycles;
    wire [31:0] service_cycles=finished_at-service_at;
    wire [31:0] sample_count=completed+32'd1;
    assign reply_data=reply[reply_address];
    integer i;

    always @(posedge clk) begin
        ticks<=ticks+1'b1;
        accept<=0; tx_start<=0; input_we<=0; core_start<=0; result_pulse<=0;
        if(tx_done) tx_pending<=0;
        if(core_done) begin ready<=1; finished_at<=ticks; end
        if(reset) begin
            state<=WAIT_PACKET; fault<=0; session<=0; half_eye<=0; ready<=0;
            completed<=0; ticks<=0; running<=0; tx_pending<=0; seen_errors<=rx_errors;
        end else if(rx_errors!=seen_errors || (packet_valid && byte_valid && !accept)) begin
            // Framing/CRC error, or bytes arrived while a committed packet was held.
            // Reject the partial eye and require an explicit fresh HELLO.
            seen_errors<=rx_errors;
            accept<=packet_valid;
            state<=WAIT_PACKET;
            session<=0; half_eye<=0; fault<=1;
        end else begin
            if(ready && (!session || fault)) begin
                ready<=0; running<=0;
            end else if(ready && !tx_pending) begin
                reply_kind<=8'hb2; reply_sequence<=expected-32'd1; reply_length<=47;
                reply[0]<=0; reply[1]<={7'd0,native0>native1}; reply[14]<={7'd0,side};
                for(i=0;i<8;i=i+1) reply[6+i]<=capture_ns[i*8 +: 8];
                for(i=0;i<4;i=i+1) begin
                    reply[2+i]<=frame_id[i*8 +: 8];
                    reply[15+i]<=native0[i*8 +: 8]; reply[19+i]<=native1[i*8 +: 8];
                    reply[23+i]<=cycles[i*8 +: 8]; reply[27+i]<=active_cycles[i*8 +: 8];
                    reply[31+i]<=service_cycles[i*8 +: 8]; reply[35+i]<=stalls[i*8 +: 8];
                    reply[39+i]<=sample_count[i*8 +: 8]; reply[43+i]<=rx_errors[i*8 +: 8];
                end
                running<=0; ready<=0; completed<=sample_count; result_pulse<=1;
                tx_pending<=1; tx_start<=1;
            end
            case(state)
                WAIT_PACKET: if(packet_valid && !accept) begin
                    if(packet_kind==8'h30 && packet_length==0) begin
                        if(!running && !tx_pending) begin
                            accept<=1; session<=1; fault<=0; half_eye<=0; completed<=0;
                            expected<=packet_sequence+32'd1;
                            reply_kind<=8'hb0; reply_sequence<=packet_sequence; reply_length<=16;
                            reply[0]<=0; reply[1]<=2; reply[2]<=COUNT; reply[3]<=2;
                            for(i=0;i<4;i=i+1) begin
                                reply[4+i]<=OMZ_FINGERPRINT[i*8 +: 8];
                                reply[8+i]<=RATE[i*8 +: 8];
                            end
                            reply[12]<=0; reply[13]<=12; reply[14]<=0; reply[15]<=0;
                            tx_pending<=1; tx_start<=1;
                        end
                    end else if(session && !fault && !running && packet_sequence==expected &&
                         ((!half_eye && packet_kind==8'h31 && packet_length==1549) ||
                          (half_eye && packet_kind==8'h32 && packet_length==1536))) begin
                        // Release RX immediately. Next payload cannot write before its
                        // ten header bytes cross UART; this copy takes <1553 clocks.
                        accept<=1; second<=half_eye; service_at<=ticks;
                        position<=0; read_address<=0; final_byte<=packet_length[10:0]-1'b1;
                        state<=PRIME;
                    end else begin
                        accept<=1; session<=0; fault<=1; half_eye<=0;
                        if(!tx_pending && !ready) begin
                            reply_kind<=8'hbf; reply_sequence<=packet_sequence; reply_length<=1;
                            reply[0]<=1; tx_pending<=1; tx_start<=1;
                        end
                    end
                end else if(half_eye && ticks-first_at>=CLOCK_HZ/4) begin
                    half_eye<=0; session<=0; fault<=1;
                end
                PRIME: begin read_address<=1; state<=COPY; end
                COPY: begin
                    position<=position+1'b1;
                    read_address<=read_address+1'b1;
                    if(second) begin
                        input_we<=1; input_address<=12'd1536+{1'b0,position}; input_data<=read_data;
                    end else if(position<4) begin
                        frame_id[position[1:0]*8 +: 8]<=read_data;
                    end else if(position<12) begin
                        capture_ns[{timestamp_byte,3'b000} +: 8]<=read_data;
                    end else if(position==12) begin
                        side<=read_data[0];
                        if(read_data>1) begin state<=WAIT_PACKET; session<=0; fault<=1; end
                    end else begin
                        input_we<=1; input_address<={1'b0,position}-12'd13; input_data<=read_data;
                    end
                    if(position==final_byte) begin
                        if(second) begin
                            half_eye<=0; expected<=expected+32'd1; state<=LAUNCH;
                        end else begin half_eye<=1; first_at<=ticks; state<=WAIT_PACKET; end
                    end
                end
                LAUNCH: begin core_start<=1; running<=1; state<=WAIT_PACKET; end
                default: state<=WAIT_PACKET;
            endcase
        end
    end
endmodule
