#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @loop(%x: tensor<128xf32, #a>, %y: tensor<128xf32, #a>, %n: index) -> tensor<128xf32, #b> {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %init = arith.constant dense<0.0> : tensor<128xf32, #b>
    %s = ttg.local_alloc %x : (tensor<128xf32, #a>) -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    ttg.barrier local
    %result = scf.for %iv = %zero to %n step %one iter_args(%last = %init) -> tensor<128xf32, #b> {
      %v = ttg.local_load %s : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
      ttg.local_store %y, %s : tensor<128xf32, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
      scf.yield %v : tensor<128xf32, #b>
    }
    tt.return %result : tensor<128xf32, #b>
  }
}
