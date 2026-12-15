#blocked = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @segmented(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i32>, %arg3: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0> : tensor<256xi32, #blocked>
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32, #blocked>
    %1 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    %3 = tt.splat %arg3 : i32 -> tensor<256xi32, #blocked>
    %4 = arith.cmpi slt, %0, %3 : tensor<256xi32, #blocked>
    %5 = tt.load %2, %4, %cst : tensor<256x!tt.ptr<i32>, #blocked>
    %6 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %7 = tt.addptr %6, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    %8 = tt.load %7, %4, %cst : tensor<256x!tt.ptr<i32>, #blocked>
    %9 = arith.cmpi ne, %8, %cst : tensor<256xi32, #blocked>
    %10:2 = "tt.scan"(%5, %9) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%arg4: i32, %arg5: i1, %arg6: i32, %arg7: i1):
      %13 = arith.addi %arg4, %arg6 : i32
      %14 = arith.select %arg7, %arg6, %13 : i32
      %15 = arith.ori %arg5, %arg7 : i1
      tt.scan.return %14, %15 : i32, i1
    }) : (tensor<256xi32, #blocked>, tensor<256xi1, #blocked>) -> (tensor<256xi32, #blocked>, tensor<256xi1, #blocked>)
    %11 = tt.splat %arg2 : !tt.ptr<i32> -> tensor<256x!tt.ptr<i32>, #blocked>
    %12 = tt.addptr %11, %0 : tensor<256x!tt.ptr<i32>, #blocked>, tensor<256xi32, #blocked>
    tt.store %12, %10#0, %4 : tensor<256x!tt.ptr<i32>, #blocked>
    tt.return
  }
}
