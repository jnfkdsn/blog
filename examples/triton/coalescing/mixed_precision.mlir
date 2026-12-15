// One 1024-element block: out[k] = x[k] + float(y[k]).
// x/out hold 1024 f32 values; y holds 1024 f16 values.
// All three base pointers are 16-byte aligned; the allocations do not overlap.
// Adapted from @load_tensors_two_types in Triton v3.8.0 test/TritonGPU/coalesce.mlir.
#initial = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:89"} {
  tt.func public @mixed_add(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %k = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #initial>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #initial>
    %ys = tt.splat %y : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>, #initial>
    %outs = tt.splat %out : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #initial>
    %px = tt.addptr %xs, %k : tensor<1024x!tt.ptr<f32>, #initial>, tensor<1024xi32, #initial>
    %py = tt.addptr %ys, %k : tensor<1024x!tt.ptr<f16>, #initial>, tensor<1024xi32, #initial>
    %po = tt.addptr %outs, %k : tensor<1024x!tt.ptr<f32>, #initial>, tensor<1024xi32, #initial>
    %a = tt.load %px : tensor<1024x!tt.ptr<f32>, #initial>
    %b = tt.load %py : tensor<1024x!tt.ptr<f16>, #initial>
    %wide = arith.extf %b : tensor<1024xf16, #initial> to tensor<1024xf32, #initial>
    %sum = arith.addf %a, %wide : tensor<1024xf32, #initial>
    tt.store %po, %sum : tensor<1024x!tt.ptr<f32>, #initial>
    tt.return
  }
}
