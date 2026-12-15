#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @branch_hoisted(%x: tensor<128xf32, #reg>, %y: tensor<128xf32, #reg>, %cond: i1) -> tensor<128xf32, #reg> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %r = scf.if %cond -> tensor<128xf32, #reg> {
      ttg.local_store %x, %a : tensor<128xf32, #reg> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %u = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %u : tensor<128xf32, #reg>
    } else {
      ttg.local_store %y, %b : tensor<128xf32, #reg> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %v = ttg.local_load %b : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %v : tensor<128xf32, #reg>
    }
    tt.return %r : tensor<128xf32, #reg>
  }
}
