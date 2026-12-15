module {
  tt.func public @multiply_add(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>, %arg4: i32) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<128xf32>
    %0 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %3 = tt.splat %arg4 : i32 -> tensor<128xi32>
    %4 = arith.cmpi slt, %0, %3 : tensor<128xi32>
    %5 = tt.load %2, %4, %cst : tensor<128x!tt.ptr<f32>>
    %6 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %7 = tt.addptr %6, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %8 = tt.load %7, %4, %cst : tensor<128x!tt.ptr<f32>>
    %9 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %10 = tt.addptr %9, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %11 = tt.load %10, %4, %cst : tensor<128x!tt.ptr<f32>>
    %12 = arith.mulf %5, %8 : tensor<128xf32>
    %13 = arith.addf %12, %11 : tensor<128xf32>
    %14 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %15 = tt.addptr %14, %0 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %15, %13, %4 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
