#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @branch(%x: tensor<128xf32, #a>, %y: tensor<128xf32, #a>, %cond: i1) -> tensor<128xf32, #b> {
    %s = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    scf.if %cond {
      ttg.local_store %x, %s : tensor<128xf32, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    } else {
      ttg.local_store %y, %s : tensor<128xf32, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    }
    %v = ttg.local_load %s : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
    tt.return %v : tensor<128xf32, #b>
  }
}
