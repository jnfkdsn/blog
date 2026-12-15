#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @affine(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i32>, %arg3: !tt.ptr<i32>, %arg4: i32) attributes {noinline = false} {
    %cst = arith.constant dense<1> : tensor<256xi32, #blocked>
    %cst_0 = arith.constant dense<0> : tensor<256xi32, #blocked>
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %1 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    %3 = tt.splat %arg4 : i32 -> tensor<256xi32, #blocked>
    %4 = arith.cmpi slt, %0, %3 : tensor<256xi32, #blocked>
    %5 = tt.load %2, %4, %cst : tensor<256x!tt.ptr<i32>, #blocked>
    %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %7 = tt.addptr %6, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    %8 = tt.load %7, %4, %cst_0 : tensor<256x!tt.ptr<i32>, #blocked>
    %9:2 = "tt.scan"(%5, %8) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32):
      %14 = arith.muli %arg7, %arg5 : i32
      %15 = arith.muli %arg7, %arg6 : i32
      %16 = arith.addi %15, %arg8 : i32
      tt.scan.return %14, %16 : i32, i32
    }) : (tensor<256xi32, #blocked>, tensor<256xi32, #blocked>) -> (tensor<256xi32, #blocked>, tensor<256xi32, #blocked>)
    %10 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %11 = tt.addptr %10, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %11, %9#0, %4 : tensor<256x!tt.ptr<i32>, #blocked>
    %12 = tt.splat %arg3 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %13 = tt.addptr %12, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %13, %9#1, %4 : tensor<256x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
