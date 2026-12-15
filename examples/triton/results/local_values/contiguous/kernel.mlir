#layout = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func public @affine_kernel(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %scale: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %bias: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #layout>
    %xbase = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %xptr = tt.addptr %xbase, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %xval = tt.load %xptr : tensor<128x!tt.ptr<f32>, #layout>
    %scalebase = tt.splat %scale : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %scaleptr = tt.addptr %scalebase, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %scaleval = tt.load %scaleptr : tensor<128x!tt.ptr<f32>, #layout>
    %biasbase = tt.splat %bias : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %biasptr = tt.addptr %biasbase, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %biasval = tt.load %biasptr : tensor<128x!tt.ptr<f32>, #layout>
    %outbase = tt.splat %out : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %outptr = tt.addptr %outbase, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %p = arith.mulf %xval, %scaleval : tensor<128xf32, #layout>
    %r = arith.addf %p, %biasval : tensor<128xf32, #layout>
    tt.store %outptr, %r : tensor<128x!tt.ptr<f32>, #layout>
    tt.return
  }
}
