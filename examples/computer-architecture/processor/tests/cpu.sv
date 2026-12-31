`timescale 1ns/1ps
// Simulation environment. Drives only the loading ports, ROM and response bus.
// The address of a 4-byte word selects 10 low index bits in one of two RAMs.
module cpu;
    reg clk=0, reset=1, boot=0, boot_we=0;
    reg [4:0] boot_dst=0;
    reg [31:0] boot_value=0;
    reg [31:0] rom [0:511], ram [0:2047];
    reg present [0:511];
    reg grant=0, reply=0, error=0;
    reg [31:0] rdata=0;
    wire [31:0] pc,ir,address,wdata,bad,next_pc,value;
    wire req,store,sent,access,write_memory,write_reg;
    wire [4:0] dest;
    wire [2:0] phase;
    wire [3:0] status;
    wire mapped = pc>=32'h1000 && pc<32'h1800 && pc[1:0]==0 && present[pc[10:2]];
    wire [31:0] instruction = mapped ? rom[pc[10:2]] : 0;
    core dut(.*);

    integer f,i,n,cycles,limit,count,tx,age,delay_g,delay_r,fail_tx;
    integer g [0:255], r [0:255];
    reg [31:0] addr,data,fail_address,held_addr,held_data;
    reg held_store;
    wire [10:0] index = {address[15],address[11:2]};
    reg [3:0] sampled;
    always @(posedge clk) if (write_memory) ram[index] <= wdata;
    initial begin
        f=$fopen("input.txt","r");
        if (!f) $fatal(1,"no input");
        if ($fscanf(f,"%d %d %d %h",limit,count,fail_tx,fail_address)!=4) $fatal;
        for (i=0;i<count;i=i+1)
            if ($fscanf(f,"%d %d",g[i],r[i])!=2) $fatal;
        for (i=0;i<512;i=i+1) present[i]=0;
        if ($fscanf(f,"%d",n)!=1) $fatal;
        for (i=0;i<n;i=i+1) begin
            if ($fscanf(f,"%h %h",addr,data)!=2) $fatal;
            rom[addr[10:2]]=data; present[addr[10:2]]=1;
        end
        for (i=0;i<2048;i=i+1)
            if ($fscanf(f,"%h",ram[i])!=1) $fatal;
        #5 clk=1; #5 clk=0;
        reset=0; boot=1; boot_we=1;
        for (i=1;i<32;i=i+1) begin
            boot_dst=i;
            if ($fscanf(f,"%h",boot_value)!=1) $fatal;
            #5 clk=1; #5 clk=0;
        end
        $fclose(f);
        boot=0; boot_we=0;
        if ($test$plusargs("dump")) begin
            $dumpfile("cpu.vcd"); $dumpvars(1,cpu); $dumpvars(1,dut);
        end
        tx=0; age=0;
        for (cycles=1;cycles<=limit;cycles=cycles+1) begin
            grant=0; reply=0; error=0; rdata=0;
            #1;
            if (phase==3) begin
                delay_g=g[tx%count]; delay_r=r[tx%count];
                if (!age) begin
                    held_addr=address; held_data=wdata; held_store=store;
                end
                if (req !== (age<=delay_g)) $fatal(1,"bad request at %0d",cycles);
                if ({address,wdata,store} !== {held_addr,held_data,held_store}) $fatal(1,"payload changed at %0d",cycles);
                grant=(age==delay_g);
                reply=(age==delay_g+delay_r);
                error=reply && tx==fail_tx && address==fail_address;
                if (reply && !error && !store) rdata=ram[index];
            end else if (req || age!=0) $fatal(1,"lost transaction at %0d",cycles);
            #4;
            sampled=status;
            if (write_memory !== (status==1 && store)) $fatal(1,"bad write enable at %0d",cycles);
            if (status!=1 && write_reg!==0) $fatal(1,"register write outside commit at %0d",cycles);
            $write("T %0d %0d %h %h %0d %h %h %b %h %h %b %b %h %h ",
                cycles,phase,pc,ir,status,bad,next_pc,write_reg,dest,value,access,store,address,wdata);
            $write("%0d %b %b %b %b %h %b ",tx,req,grant,reply,error,rdata,sent);
            if (reply) tx=tx+1;
            if (phase==3 && !reply) age=age+1; else age=0;
            clk=1;
            #1;
            $write("%h",pc);
            for (i=1;i<32;i=i+1) $write(" %h",dut.rf.bank[i]);
            $display("");
            #4 clk=0;
            if (sampled>1) $finish;
        end
        $finish;
    end
endmodule
