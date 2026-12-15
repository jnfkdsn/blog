module {
  tt.func public @materialize_probabilities(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.44269502> : tensor<1024xf32>
    %cst_0 = arith.constant dense<0xFF800000> : tensor<1024xf32>
    %cst_1 = arith.constant dense<1024> : tensor<1024xi32>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %2 = arith.muli %0, %c1024_i32 : i32
    %3 = tt.addptr %arg0, %2 : !tt.ptr<f32>, i32
    %4 = tt.splat %3 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %5 = tt.addptr %4, %1 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %6 = arith.cmpi slt, %1, %cst_1 : tensor<1024xi32>
    %7 = tt.load %5, %6, %cst_0 : tensor<1024x!tt.ptr<f32>>
    %8 = "tt.reduce"(%7) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %20 = arith.maxnumf %arg2, %arg3 : f32
      tt.reduce.return %20 : f32
    }) : (tensor<1024xf32>) -> f32
    %9 = tt.splat %8 : f32 -> tensor<1024xf32>
    %10 = arith.subf %7, %9 : tensor<1024xf32>
    %11 = arith.mulf %10, %cst : tensor<1024xf32>
    %12 = math.exp2 %11 : tensor<1024xf32>
    %13 = "tt.reduce"(%12) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %20 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %20 : f32
    }) : (tensor<1024xf32>) -> f32
    %14 = tt.splat %13 : f32 -> tensor<1024xf32>
    %15 = arith.divf %12, %14 : tensor<1024xf32>
    %16 = tt.addptr %arg1, %2 : !tt.ptr<f16>, i32
    %17 = tt.splat %16 : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
    %18 = tt.addptr %17, %1 : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
    %19 = arith.truncf %15 : tensor<1024xf32> to tensor<1024xf16>
    tt.store %18, %19, %6 : tensor<1024x!tt.ptr<f16>>
    tt.return
  }
}
