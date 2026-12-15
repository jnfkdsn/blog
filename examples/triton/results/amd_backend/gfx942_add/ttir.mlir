module {
  tt.func public @add(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 256 : i32, start = 0 : i32} : tensor<256xi32>
    %1 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %3 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %4 = tt.addptr %3, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %5 = tt.load %4 : tensor<256x!tt.ptr<f32>>
    %6 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>>
    %7 = tt.addptr %6, %0 : tensor<256x!tt.ptr<f32>>, tensor<256xi32>
    %8 = tt.load %7 : tensor<256x!tt.ptr<f32>>
    %9 = arith.addf %5, %8 : tensor<256xf32>
    tt.store %2, %9 : tensor<256x!tt.ptr<f32>>
    tt.return
  }
}
