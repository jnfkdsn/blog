// Inputs to both carry networks mean a + b + cin.
// The ALU folds subtraction into b and cin before using a network.
module ripple #(parameter W=4) (
    input wire [W-1:0] a, b, input wire cin,
    output wire [W:0] c, output wire [W-1:0] sum
);
    assign c[0] = cin;
    for (genvar i=0; i<W; i=i+1) begin: bit_add
        wire p = a[i] ^ b[i];
        assign sum[i] = p ^ c[i];
        assign c[i+1] = (a[i] & b[i]) | (p & c[i]);
    end
endmodule

// At row r, position i summarizes up to 2**r consecutive bits ending at i.
// Every position ultimately knows the carry function of its entire prefix.
module prefix_adder #(parameter W=4) (
    input wire [W-1:0] a, b, input wire cin,
    output wire [W:0] c, output wire [W-1:0] sum
);
    localparam L=$clog2(W);
    wire [W-1:0] g [0:L], p [0:L];
    assign g[0] = a & b;
    assign p[0] = a ^ b;
    for (genvar r=0; r<L; r=r+1) begin: row
        localparam K=1<<r;
        for (genvar i=0; i<W; i=i+1) begin: span
            if (i<K) begin: keep
                assign g[r+1][i] = g[r][i];
                assign p[r+1][i] = p[r][i];
            end else begin: join_pair
                assign g[r+1][i] = g[r][i] | (p[r][i] & g[r][i-K]);
                assign p[r+1][i] = p[r][i] & p[r][i-K];
            end
        end
    end
    assign c[0] = cin;
    assign c[W:1] = g[L] | (p[L] & {W{cin}});
    assign sum = p[0] ^ c[W-1:0];
endmodule

module word_alu #(parameter W=4) (
    input wire [W-1:0] a, b, input wire sub,
    output wire [W-1:0] y, output wire carry, overflow,
    // less_* are defined only for the subtraction operation.
    output wire less_signed, less_unsigned
);
    wire [W:0] c;
    wire [W-1:0] rhs = b ^ {W{sub}};
    prefix_adder #(W) add(a, rhs, sub, c, y);
    assign carry = c[W];
    assign overflow = c[W] ^ c[W-1];
    assign less_signed = y[W-1] ^ overflow;
    assign less_unsigned = ~carry;
endmodule
