#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @add(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %1 = amdg.buffer_load %arg0[%0] : tensor<256xf32, #blocked>
    %2 = amdg.buffer_load %arg1[%0] : tensor<256xf32, #blocked>
    %3 = arith.addf %1, %2 : tensor<256xf32, #blocked>
    amdg.buffer_store %3, %arg2[%0] : tensor<256xf32, #blocked>
    tt.return
  }
}

