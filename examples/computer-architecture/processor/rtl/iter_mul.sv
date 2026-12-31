// Unsigned, W >= 1. A reset cancels all pending work. No overlap between
// accepting a new pair and retiring the old product in this implementation.
module iter_mul #(parameter W=4) (
    input wire clk, reset, in_valid, output wire in_ready,
    input wire [W-1:0] a, b, output wire out_valid,
    input wire out_ready, output wire [2*W-1:0] product
);
    localparam [1:0] IDLE=0, RUN=1, HOLD=2;
    reg [1:0] state;
    reg [2*W-1:0] p, u;
    reg [W-1:0] v;
    reg [$clog2(W+1)-1:0] left;
    assign in_ready = !reset && state == IDLE;
    assign out_valid = !reset && state == HOLD;
    assign product = p;

    always @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            p <= 0; u <= 0; v <= 0; left <= 0;
        end else case (state)
            IDLE: if (in_valid) begin
                p <= 0;
                u <= {{W{1'b0}}, a};
                v <= b;
                left <= W;
                state <= RUN;
            end
            RUN: begin
                if (v[0]) p <= p + u;
                u <= u << 1;
                v <= v >> 1;
                left <= left - 1'b1;
                if (left == 1) state <= HOLD;
            end
            HOLD: if (out_ready) state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
