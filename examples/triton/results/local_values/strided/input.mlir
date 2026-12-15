#layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func private @affine(%x: tensor<128xf32, #layout>, %scale: tensor<128xf32, #layout>, %bias: tensor<128xf32, #layout>) -> tensor<128xf32, #layout> {
    %p = arith.mulf %x, %scale : tensor<128xf32, #layout>
    %r = arith.addf %p, %bias : tensor<128xf32, #layout>
    tt.return %r : tensor<128xf32, #layout>
  }
}
