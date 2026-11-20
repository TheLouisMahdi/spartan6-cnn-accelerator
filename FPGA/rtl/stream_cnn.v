// Exact OMZ arithmetic in four/eight output-channel lanes. Each cycle can
// broadcast one activation and issue one independently addressed MAC per lane.
// Collected from: Chen, Emer and Sze, Eyeriss (ISCA 2016), on local reuse — https://dspace.mit.edu/entities/publication/f6342515-2b7d-411c-a8ad-a9edb23dd394
module stream_cnn #(parameter integer LANES=4)(
    input wire clk, reset, start, input_we,
    input wire [11:0] input_address, input wire [7:0] input_data,
    output reg busy=0, done=0,
    output reg signed [31:0] native0=0, native1=0,
    output reg [31:0] cycles=0, active_cycles=0);
    `include "generated/omz_config.vh"
    localparam IDLE=0, BIAS=1, ISSUE=2, DRAIN1=3, DRAIN2=4, DRAIN3=5,
        QUANT=6, WRITE=7, ADVANCE=8;
    localparam L0_WORDS=((10+LANES-1)/LANES)*27;
    localparam L1_END=L0_WORDS+((20+LANES-1)/LANES)*90;
    localparam L2_END=L1_END+((50+LANES-1)/LANES)*180;

    reg [3:0] state=IDLE;
    reg [1:0] layer=0, cell_index=0, kx=0, ky=0;
    reg [3:0] x=0, y=0, writer=0;
    reg [5:0] channel=0;
    reg [4:0] group_id=0;
    reg [7:0] term=0;
    reg [11:0] channel_base=0, weight_base=0, output_index=0, write_index=0;
    reg [31:0] elapsed=0, active=0;
    reg read_valid=0, multiply_valid=0, product_valid=0;

    wire [3:0] last_xy=layer==0 ? 4'd14 : layer==1 ? 4'd5 : 4'd3;
    wire [6:0] channels=layer==0 ? 7'd10 : layer==1 ? 7'd20 : layer==2 ? 7'd50 : 7'd2;
    wire [7:0] terms=layer==0 ? 8'd27 : layer==1 ? 8'd90 : layer==2 ? 8'd180 : 8'd50;
    wire [11:0] plane=layer==0 ? 12'd225 : layer==1 ? 12'd36 : 12'd16;
    wire [6:0] writer_channel={1'b0,channel}+{3'd0,writer};
    wire [6:0] next_channel={1'b0,channel}+LANES;
    wire final_writer=writer==LANES-1 || writer_channel+7'd1==channels;
    wire [11:0] kernel_y={7'd0,y,1'b0}+cell_index[1]+ky;
    wire [11:0] kernel_x={7'd0,x,1'b0}+cell_index[0]+kx;
    wire [11:0] third_y={8'd0,y}+ky;
    reg [11:0] address;
    always @* begin
        case(layer)
            0: address=channel_base+(kernel_y<<5)+kernel_x;
            1: address=channel_base+(kernel_y<<4)-kernel_y+kernel_x;
            2: address=channel_base+(third_y<<2)+(third_y<<1)+{8'd0,x}+kx;
            3: address=channel_base+{6'd0,y,2'd0}+x;
        endcase
    end
    wire signed [31:0] a_data, b_data;
    wire signed [31:0] activation=layer[0] ? b_data : a_data;
    wire signed [16:0] centered=$signed({9'd0,input_data})-17'sd127;
    wire signed [16:0] normalized=(centered<<<8)+centered+(input_data==255 ? 17'sd1 : 17'sd0);
    wire write_output=state==WRITE && layer<3 && !reset;
    wire [11:0] write_address=write_index;
    wire signed [31:0] values[0:LANES-1];
    wire signed [31:0] write_value=values[writer];
    wire load_input=input_we && !busy && input_address<3072 && !reset;
    wire [11:0] a_write_address=load_input ? input_address : write_address;
    wire signed [31:0] a_write_data=load_input ? {{15{normalized[16]}},normalized} : write_value;
    stream_activation bank_a(clk,state==ISSUE && !layer[0],address,a_data,
        load_input || (write_output && layer==1),a_write_address,a_write_data);
    stream_activation bank_b(clk,state==ISSUE && layer[0],address,b_data,
        write_output && !layer[0],write_address,write_value);

    wire [11:0] weight_address=weight_base+{4'd0,term};
    reg [1:0] page;
    wire [16*LANES-1:0] word0, word1, word2;
    wire [48*LANES-1:0] bias_word;
    generate if(LANES==4) begin: p4
        stream_weight_page #(64,"generated/stream_p4_w0.hex") r0(clk,weight_address[9:0],word0);
        stream_weight_page #(64,"generated/stream_p4_w1.hex") r1(clk,weight_address[9:0],word1);
        stream_weight_page #(64,"generated/stream_p4_w2.hex") r2(clk,weight_address[9:0],word2);
        stream_bias_rom #(192,"generated/stream_p4_b.hex") biases(group_id,bias_word);
    end else if(LANES==8) begin: p8
        stream_weight_page #(128,"generated/stream_p8_w0.hex") r0(clk,weight_address[9:0],word0);
        stream_weight_page #(128,"generated/stream_p8_w1.hex") r1(clk,weight_address[9:0],word1);
        assign word2=0;
        stream_bias_rom #(384,"generated/stream_p8_b.hex") biases(group_id,bias_word);
    end else begin: unsupported
        LANES_must_be_4_or_8 invalid_configuration();
    end endgenerate
    wire [16*LANES-1:0] word_data=page==0 ? word0 : page==1 ? word1 : word2;
    always @(posedge clk) begin
        page<=weight_address[11:10];
        if(reset) begin read_valid<=0; multiply_valid<=0; product_valid<=0; end
        else begin
            read_valid<=state==ISSUE;
            multiply_valid<=read_valid;
            product_valid<=multiply_valid;
        end
    end

    wire signed [47:0] rounding=layer<2 ? 48'sd8192 : 48'sd16384;
    genvar i;
    generate for(i=0;i<LANES;i=i+1) begin: pe
        wire live=({1'b0,channel}+i)<channels;
        wire signed [15:0] weight=word_data[i*16 +: 16];
        wire signed [17:0] lower=$signed({1'b0,activation[16:0]});
        wire signed [14:0] upper=activation[31:17];
        // Collected from: AMD Spartan-6 DSP48A1 Slice User Guide UG389 — https://docs.amd.com/v/u/en-US/ug389
        // Two signed DSP-sized products cover a 32x16 multiply without truncation.
        (* use_dsp48="yes" *) reg signed [33:0] lo;
        (* use_dsp48="yes" *) reg signed [30:0] hi;
        (* use_dsp48="no" *) reg signed [47:0] product, accumulator;
        reg signed [31:0] maximum, value;
        wire signed [47:0] lo_ext={{14{lo[33]}},lo};
        wire signed [47:0] hi_shift={hi,17'd0};
        wire signed [47:0] rounded=accumulator+rounding;
        wire signed [31:0] quantized=layer<2 ? rounded[45:14] : rounded[46:15];
        wire signed [31:0] pooled=quantized>maximum ? quantized : maximum;
        assign values[i]=value;
        always @(posedge clk) begin
            if(read_valid && live) begin lo<=lower*weight; hi<=upper*weight; end
            if(multiply_valid && live) product<=lo_ext+hi_shift;
            if(state==BIAS && live) accumulator<=bias_word[i*48 +: 48];
            else if(product_valid && live) accumulator<=accumulator+product;
            if(reset || (state==IDLE && start)) maximum<=32'sh80000000;
            else if(state==QUANT && live) begin
                if(layer>=2) value<=quantized;
                else if(cell_index==3) begin
                    value<=pooled<0 ? 32'sd0 : pooled;
                    maximum<=32'sh80000000;
                end else maximum<=pooled;
            end
        end
    end endgenerate

    reg signed [31:0] max0, max1;
    always @(posedge clk) begin
        done<=0;
        if(busy) elapsed<=elapsed+1'b1;
        if(product_valid) active<=active+1'b1;
        if(reset) begin state<=IDLE; busy<=0; cycles<=0; active_cycles<=0; end
        else case(state)
            IDLE: if(start) begin
                busy<=1; elapsed<=0; active<=0; layer<=0; cell_index<=0;
                x<=0; y<=0; channel<=0; group_id<=0; term<=0; kx<=0; ky<=0;
                channel_base<=0; weight_base<=0; output_index<=0;
                max0<=32'sh80000000; max1<=32'sh80000000;
                state<=BIAS;
            end
            BIAS: state<=ISSUE;
            ISSUE: if(term==terms-1'b1) state<=DRAIN1;
                   else begin
                       term<=term+1'b1;
                       if(layer==3) channel_base<=channel_base+12'd16;
                       else if(kx!=2) kx<=kx+1'b1;
                       else begin
                           kx<=0;
                           if(ky!=2) ky<=ky+1'b1;
                           else begin
                               ky<=0;
                               channel_base<=channel_base+(layer==0 ? 12'd1024 : layer==1 ? 12'd225 : 12'd36);
                           end
                       end
                   end
            DRAIN1: state<=DRAIN2;
            DRAIN2: state<=DRAIN3;
            DRAIN3: begin
                term<=0; kx<=0; ky<=0; channel_base<=0;
                state<=QUANT;
            end
            QUANT: if(layer>=2 || cell_index==3) begin
                       cell_index<=0; writer<=0; write_index<=output_index; state<=WRITE;
                   end else begin cell_index<=cell_index+1'b1; state<=BIAS; end
            WRITE: begin
                if(layer==3) begin
                    if(writer_channel==0 && write_value>max0) max0<=write_value;
                    if(writer_channel==1 && write_value>max1) max1<=write_value;
                end
                if(final_writer) state<=ADVANCE;
                else begin writer<=writer+1'b1; write_index<=write_index+plane; end
            end
            ADVANCE: begin
                state<=BIAS;
                if(x==last_xy && y==last_xy) begin
                    x<=0; y<=0; group_id<=group_id+1'b1;
                    if(next_channel>=channels) begin
                        channel<=0; output_index<=0;
                        if(layer==3) begin
                            native0<=max0; native1<=max1; busy<=0; done<=1;
                            cycles<=elapsed+1'b1; active_cycles<=active;
                            state<=IDLE;
                        end else begin
                            layer<=layer+1'b1;
                            weight_base<=layer==0 ? L0_WORDS : layer==1 ? L1_END : L2_END;
                        end
                    end else begin
                        channel<=next_channel[5:0];
                        weight_base<=weight_base+terms;
                        output_index<=write_index+1'b1;
                    end
                end else begin
                    output_index<=output_index+1'b1;
                    if(x==last_xy) begin x<=0; y<=y+1'b1; end
                    else x<=x+1'b1;
                end
            end
            default: begin busy<=0; state<=IDLE; end
        endcase
    end
endmodule

// Collected from: AMD XCN11014, BRAM initialization limits — https://docs.amd.com/v/u/en-US/xcn11014
// Coefficients target full 18Kb blocks. Biases are distributed ROM.
module stream_weight_page #(parameter WIDTH=64, parameter FILE="")(
    input wire clk, input wire [9:0] address, output reg [WIDTH-1:0] data);
    (* rom_style="block" *) reg [WIDTH-1:0] memory[0:1023];
    initial $readmemh(FILE,memory);
    always @(posedge clk) data<=memory[address];
endmodule

module stream_bias_rom #(parameter WIDTH=192, parameter FILE="")(
    input wire [4:0] address, output wire [WIDTH-1:0] data);
    (* rom_style="distributed" *) reg [WIDTH-1:0] memory[0:31];
    initial $readmemh(FILE,memory);
    assign data=memory[address];
endmodule

// Collected from: AMD Spartan-6 Block RAM User Guide UG383 — https://docs.amd.com/v/u/en-US/ug383
// Explicit 1024x32 pages avoid rounding a 3-page activation bank to 4096 words.
module stream_activation(input wire clk,read_enable,
    input wire [11:0] read_address, output wire signed [31:0] read_data,
    input wire write_enable, input wire [11:0] write_address, input wire signed [31:0] write_data);
    reg [1:0] read_page;
    wire signed [31:0] pages[0:2];
    always @(posedge clk) if(read_enable) read_page<=read_address[11:10];
    assign read_data=read_page==0 ? pages[0] : read_page==1 ? pages[1] : pages[2];
    genvar p;
    generate for(p=0;p<3;p=p+1) begin: bank
        (* ram_style="block" *) reg signed [31:0] memory[0:1023];
        reg signed [31:0] value;
        always @(posedge clk) begin
            if(write_enable && write_address[11:10]==p) memory[write_address[9:0]]<=write_data;
            if(read_enable && read_address[11:10]==p) value<=memory[read_address[9:0]];
        end
        assign pages[p]=value;
    end endgenerate
endmodule
