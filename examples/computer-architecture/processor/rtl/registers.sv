// Two combinational reads. One write at the rising edge. Index zero reads zero.
// Synchronous reset and explicit initialization are choices of this small model.
module registers #(parameter W=32) (
    input wire clk, reset, we, input wire [4:0] dst, src_a, src_b,
    input wire [W-1:0] data, output wire [W-1:0] a, b
);
    reg [W-1:0] bank [1:31];
    integer i;
    assign a = (src_a == 0) ? 0 : bank[src_a];
    assign b = (src_b == 0) ? 0 : bank[src_b];
    always @(posedge clk) begin
        if (reset) begin
            for (i=1; i<32; i=i+1)
                bank[i] <= 0;
        end else if (we && dst != 0)
            bank[dst] <= data;
    end
endmodule
