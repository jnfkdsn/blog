#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 16 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @softmax_stage(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<i32>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<f32>, %arg5: !tt.ptr<f32>) attributes {noinline = false} {
    %c1000_i32 = arith.constant 1000 : i32
    %cst = arith.constant dense<0xFF800000> : tensor<1024xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant 1.000000e+00 : f32
    %cst_2 = arith.constant dense<1000> : tensor<1024xi32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %2 = tt.addptr %arg2, %0 : !tt.ptr<i32>, i32
    %3 = tt.load %2 : !tt.ptr<i32>
    %4 = arith.muli %0, %c1000_i32 : i32
    %5 = tt.addptr %arg0, %4 : !tt.ptr<f32>, i32
    %6 = tt.splat %5 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %7 = tt.addptr %6, %1 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %8 = tt.splat %3 : i32 -> tensor<1024xi32, #blocked>
    %9 = arith.cmpi slt, %1, %8 : tensor<1024xi32, #blocked>
    %10 = tt.load %7, %9, %cst : tensor<1024x!tt.ptr<f32>, #blocked>
    %11 = "tt.reduce"(%10) <{axis = 0 : i32}> ({
    ^bb0(%arg6: f32, %arg7: f32):
      %25 = arith.maxnumf %arg6, %arg7 : f32
      tt.reduce.return %25 : f32
    }) {allocation.offset = 0 : i32} : (tensor<1024xf32, #blocked>) -> f32
    %12 = arith.cmpi sgt, %3, %c0_i32 : i32
    %13 = arith.select %12, %11, %cst_0 : f32
    %14 = tt.splat %13 : f32 -> tensor<1024xf32, #blocked>
    %15 = arith.subf %10, %14 : tensor<1024xf32, #blocked>
    %16 = math.exp %15 : tensor<1024xf32, #blocked>
    %17 = "tt.reduce"(%16) <{axis = 0 : i32}> ({
    ^bb0(%arg6: f32, %arg7: f32):
      %25 = arith.addf %arg6, %arg7 : f32
      tt.reduce.return %25 : f32
    }) {allocation.offset = 0 : i32} : (tensor<1024xf32, #blocked>) -> f32
    %18 = arith.select %12, %17, %cst_1 : f32
    %19 = tt.addptr %arg1, %4 : !tt.ptr<f32>, i32
    %20 = tt.splat %19 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %21 = tt.addptr %20, %1 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %22 = tt.splat %18 : f32 -> tensor<1024xf32, #blocked>
    %23 = arith.divf %16, %22 : tensor<1024xf32, #blocked>
    %24 = arith.cmpi slt, %1, %cst_2 : tensor<1024xi32, #blocked>
    tt.store %21, %23, %24 : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

