#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @loop(%arg0: tensor<128xi32, #blocked>, %arg1: i32) -> tensor<128xi32, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<1> : tensor<128xi32, #blocked>
    %0 = scf.for %arg2 = %c0_i32 to %arg1 step %c1_i32 iter_args(%arg3 = %arg0) -> (tensor<128xi32, #blocked>)  : i32 {
      %1 = arith.addi %arg3, %cst : tensor<128xi32, #blocked>
      scf.yield %1 : tensor<128xi32, #blocked>
    }
    tt.return %0 : tensor<128xi32, #blocked>
  }
}

