#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 8 : i32}) {
    %0 = tt.get_program_id x : i32
    %c256_i32 = arith.constant 256 : i32
    %1 = arith.muli %0, %c256_i32 : i32
    %2 = tt.splat %1 : i32 -> tensor<256xi32, #blocked>
    %3 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %4 = arith.addi %2, %3 : tensor<256xi32, #blocked>
    %5 = tt.splat %arg2 : i32 -> tensor<256xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<256xi32, #blocked>
    %7 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xi32, #blocked>
    %cst = arith.constant dense<-7.000000e+00> : tensor<256xf16, #blocked>
    %9 = tt.load %8, %6, %cst : tensor<256x!tt.ptr<f16>, #blocked>
    %10 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<256x!tt.ptr<f16>, #blocked>, tensor<256xi32, #blocked>
    tt.store %11, %9 : tensor<256x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

