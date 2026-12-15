#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#regA = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#regB = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @scratch(%x: tensor<128xf32, #regA>) -> (tensor<128xf32, #regA>, tensor<128xf32, #regB>) {
    %a = ttg.local_alloc %x : (tensor<128xf32, #regA>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %c = ttg.convert_layout %x : tensor<128xf32, #regA> -> tensor<128xf32, #regB>
    %v = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #regA>
    tt.return %v, %c : tensor<128xf32, #regA>, tensor<128xf32, #regB>
  }
}
