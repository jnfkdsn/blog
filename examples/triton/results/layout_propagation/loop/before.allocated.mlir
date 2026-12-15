#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 512 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @loop(%arg0: tensor<128xi32, #blocked>, %arg1: i32) -> tensor<128xi32, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<128xi32, #blocked1>
    %0 = ttg.convert_layout %arg0 {allocation.offset = 0 : i32} : tensor<128xi32, #blocked> -> tensor<128xi32, #blocked1>
    %1 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %0) -> (tensor<128xi32, #blocked1>)  : i32 {
      %3 = arith.addi %arg3, %cst : tensor<128xi32, #blocked1>
      scf.yield %3 : tensor<128xi32, #blocked1>
    }
    %2 = ttg.convert_layout %1 {allocation.offset = 0 : i32} : tensor<128xi32, #blocked1> -> tensor<128xi32, #blocked>
    tt.return %2 : tensor<128xi32, #blocked>
  }
}

