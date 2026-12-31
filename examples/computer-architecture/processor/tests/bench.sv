`timescale 1ns/1ps
// Simulation only. Sample values BEFORE the scheduled nonblocking updates.
// Values after an edge can be read at the following sample (or in the VCD).
module bench #(parameter W=4);
    reg clk=0, reset=1, valid=0, ready=0, we=0, sub=0;
    reg [W-1:0] x=0, y=0;
    reg [4:0] dst=0, ra=0, rb=0;
    reg [W-1:0] wd=0;
    wire [W-1:0] q1, q2, r, sum1, sum2;
    wire [W:0] c1, c2;
    wire [2*W-1:0] product;
    wire ir, ov, carry, overflow, lt, ltu;

    ripple #(W) slow(x, y, sub, c1, sum1);
    prefix_adder #(W) fast(x, y, sub, c2, sum2);
    word_alu #(W) alu(x, y, sub, r, carry, overflow, lt, ltu);
    registers #(W) rf(clk, reset, we, dst, ra, rb, wd, q1, q2);
    iter_mul #(W) dut(clk, reset, valid, ir, x, y, ov, ready, product);

    integer f, n, k;
    initial begin
        if ($test$plusargs("dump")) begin
            $dumpfile("wave.vcd");
            $dumpvars(0, bench);
        end
        f = $fopen("vectors.txt","r");
        if (!f) $fatal(1, "vectors");
        // One explicit reset edge precedes the numbered samples.
        #5 clk=1; #5 clk=0;
        while (!$feof(f)) begin
            n=$fscanf(f, "%d %d %d %d %d %d %d %d %d %d %d",
                      k, reset, valid, ready, x, y, sub, we, dst, ra, rb);
            if (n==11) begin
                n=$fscanf(f, "%d", wd);
                if(n!=1) $fatal(1,"missing register data");
                #5 clk=1;
                $display("S %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                    k, dut.state, dut.left, dut.p, dut.u, dut.v, ir, ov,
                    product, q1, q2, r, carry, overflow, lt, ltu,
                    c1, c2, sum1, sum2);
                #5 clk=0;
            end else if(!$feof(f)) $fatal(1,"bad vector");
        end
        $fclose(f);
        $finish;
    end
endmodule
