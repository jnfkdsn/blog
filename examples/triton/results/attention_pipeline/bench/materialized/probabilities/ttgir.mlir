#blocked = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @materialize_probabilities(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1024> : tensor<1024xi32, #blocked>
    %c1024_i32 = arith.constant 1024 : i32
    %cst_0 = arith.constant dense<0xFF800000> : tensor<1024xf32, #blocked>
    %cst_1 = arith.constant dense<1.44269502> : tensor<1024xf32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %2 = arith.muli %0, %c1024_i32 : i32
    %3 = tt.addptr %arg0, %2 : !tt.ptr<f32>, i32
    %4 = tt.splat %3 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %5 = tt.addptr %4, %1 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %1, %cst : tensor<1024xi32, #blocked>
    %7 = tt.load %5, %6, %cst_0 : tensor<1024x!tt.ptr<f32>, #blocked>
    %8 = "tt.reduce"(%7) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %20 = arith.maxnumf %arg2, %arg3 : f32
      tt.reduce.return %20 : f32
    }) : (tensor<1024xf32, #blocked>) -> f32
    %9 = tt.splat %8 : f32 -> tensor<1024xf32, #blocked>
    %10 = arith.subf %7, %9 : tensor<1024xf32, #blocked>
    %11 = arith.mulf %10, %cst_1 : tensor<1024xf32, #blocked>
    %12 = math.exp2 %11 : tensor<1024xf32, #blocked>
    %13 = "tt.reduce"(%12) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %20 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %20 : f32
    }) : (tensor<1024xf32, #blocked>) -> f32
    %14 = tt.splat %13 : f32 -> tensor<1024xf32, #blocked>
    %15 = arith.divf %12, %14 : tensor<1024xf32, #blocked>
    %16 = tt.addptr %arg1, %2 : !tt.ptr<f16>, i32
    %17 = tt.splat %16 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>, #blocked>
    %18 = tt.addptr %17, %1 : tensor<1024x!tt.ptr<f16>, #blocked>, tensor<1024xi32, #blocked>
    %19 = arith.truncf %15 : tensor<1024xf32, #blocked> to tensor<1024xf16, #blocked>
    tt.store %18, %19, %6 : tensor<1024x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
