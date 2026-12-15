#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @add(%arg0: tensor<1024xf32, #blocked>, %arg1: tensor<1024xf32, #blocked>) -> tensor<1024xf32, #blocked> {
    %0 = arith.addf %arg0, %arg1 : tensor<1024xf32, #blocked>
    tt.return %0 : tensor<1024xf32, #blocked>
  }
  tt.func @row_sum(%arg0: tensor<4x32xf32, #blocked1>) -> tensor<4xf32, #blocked> {
    %0 = "tt.reduce"(%arg0) <{axis = 1 : i32}> ({
    ^bb0(%arg1: f32, %arg2: f32):
      %2 = arith.addf %arg1, %arg2 : f32
      tt.reduce.return %2 : f32
    }) : (tensor<4x32xf32, #blocked1>) -> tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %1 = ttg.convert_layout %0 : tensor<4xf32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<4xf32, #blocked>
    tt.return %1 : tensor<4xf32, #blocked>
  }
  tt.func @row_indices() -> tensor<4x32xi32, #blocked1> {
    %0 = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #blocked>
    %1 = ttg.convert_layout %0 : tensor<4xi32, #blocked> -> tensor<4xi32, #ttg.slice<{dim = 1, parent = #blocked2}>>
    %2 = tt.expand_dims %1 {axis = 1 : i32} : tensor<4xi32, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<4x1xi32, #blocked2>
    %3 = ttg.convert_layout %2 : tensor<4x1xi32, #blocked2> -> tensor<4x1xi32, #blocked3>
    %4 = tt.broadcast %3 : tensor<4x1xi32, #blocked3> -> tensor<4x32xi32, #blocked3>
    %5 = ttg.convert_layout %4 : tensor<4x32xi32, #blocked3> -> tensor<4x32xi32, #blocked1>
    tt.return %5 : tensor<4x32xi32, #blocked1>
  }
}

