// A non-overlapping RV32 teaching subset. The environment supplies ROM and RAM.
// No ready/valid traffic during reset or boot. All normal instructions retire in W.
module core (
    input wire clk, reset, boot, boot_we,
    input wire [4:0] boot_dst, input wire [31:0] boot_value,
    output reg [31:0] pc, input wire mapped, input wire [31:0] instruction,
    output wire req, store, output reg [31:0] address, output wire [31:0] wdata,
    input wire grant, reply, error, input wire [31:0] rdata,
    output wire write_memory, output wire write_reg,
    output wire [4:0] dest, output reg [31:0] value,
    output reg [2:0] phase, output reg [31:0] ir, next_pc,
    output reg [3:0] status, output reg [31:0] bad,
    output wire access, output reg sent
);
    localparam F=0, D=1, X=2, M=3, W=4;
    localparam NONE=0, COMMIT=1, FINISH=2, FETCH=3, UNSUPPORTED=4,
               TARGET=5, ALIGN=6, RANGE=7, RESPONSE=8;
    wire active = !reset && !boot;
    wire [6:0] op = ir[6:0];
    wire [2:0] f3 = ir[14:12];
    wire rr = op==7'h33 && ((f3==0 && (ir[31:25]==0 || ir[31:25]==32))
                          || (f3==2 && ir[31:25]==0));
    wire addi = op==7'h13 && f3==0;
    wire load = op==7'h03 && f3==2;
    assign store = op==7'h23 && f3==2;
    assign access = load || store;
    wire branch = op==7'h63 && (f3==0 || f3==1);
    wire jal = op==7'h6f;
    wire jalr = op==7'h67 && f3==0;
    wire legal = rr || addi || access || branch || jal || jalr;
    assign dest = ir[11:7];

    reg [31:0] a,b;                       // D -> X; b also supplies SW until W
    wire [31:0] qa,qb;
    assign write_reg = status==COMMIT && !store && !branch && dest!=0;
    registers #(32) rf(clk,reset,boot ? boot_we : write_reg,
                       boot ? boot_dst : dest,ir[19:15],ir[24:20],
                       boot ? boot_value : value,qa,qb);

    wire [31:0] imm_i = {{20{ir[31]}},ir[31:20]};
    wire [31:0] imm_s = {{20{ir[31]}},ir[31:25],ir[11:7]};
    wire [31:0] imm_b = {{19{ir[31]}},ir[31],ir[7],ir[30:25],ir[11:8],1'b0};
    wire [31:0] imm_j = {{11{ir[31]}},ir[31],ir[19:12],ir[20],ir[30:21],1'b0};
    wire [31:0] imm = store ? imm_s : branch ? imm_b : jal ? imm_j : imm_i;

    // D uses the same adder as X. Branch equality uses separate logic.
    wire [31:0] lhs = (phase==D || jal || branch) ? pc : a;
    wire [31:0] rhs = phase==D ? 32'd4 : rr ? b : imm;
    wire sub = phase==X && rr && (ir[30] || f3==2);
    wire [31:0] y;
    wire lt;
    word_alu #(32) arithmetic(.a(lhs),.b(rhs),.sub(sub),.y(y),.less_signed(lt));
    wire taken = jal || jalr || (branch && ((a!=b)==ir[12]));
    wire [31:0] target = jalr ? {y[31:1],1'b0} : y;
    wire data_ok = y[31:12]==20'h2 || y[31:12]==20'h8;

    assign req = active && phase==M && !sent;
    assign wdata = store ? b : 0;
    wire accept = req && grant;
    wire done = reply && (sent || accept);
    assign write_memory = status==COMMIT && store;

    // Combinational observations on the arriving edge. No write on any fault.
    always @* begin
        status = NONE;
        bad = 0;
        if (active) case (phase)
            F: if (pc==32'h1800) status=FINISH;
               else if (!mapped) begin status=FETCH; bad=pc; end
            D: if (!legal) status=UNSUPPORTED;
            X: if (taken && target[1:0]!=0) begin status=TARGET; bad=target; end
               else if (access && y[1:0]!=0) begin status=ALIGN; bad=y; end
               else if (access && !data_ok) begin status=RANGE; bad=y; end
            M: if (done && error) begin status=RESPONSE; bad=address; end
            W: status=COMMIT;
        endcase
    end

    always @(posedge clk) begin
        if (reset) begin
            pc<=32'h1000; phase<=F; sent<=0;
            a<=0; b<=0; ir<=0; value<=0; address<=0; next_pc<=0;
        end else if (active && (status==NONE || status==COMMIT)) case (phase)
            F: begin ir<=instruction; phase<=D; end
            D: begin a<=qa; b<=qb; next_pc<=y; phase<=X; end
            X: begin
                if (taken) next_pc<=target;
                if (jal || jalr) value<=next_pc;   // old next_pc = PC+4
                else if (rr && f3==2) value<={31'b0,lt};
                else value<=y;
                if (access) begin address<=y; sent<=0; phase<=M; end
                else phase<=W;
            end
            M: if (done) begin
                   if (load) value<=rdata;
                   sent<=0; phase<=W;
               end else if (accept) sent<=1;
            W: begin pc<=next_pc; phase<=F; end
        endcase
    end
endmodule
