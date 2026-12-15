module {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant dense<64> : tensor<64x1xi32>
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32>
    %c64_i64 = arith.constant 64 : i64
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c256_i64 = arith.constant 256 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c64_i32, %c256_i32], [%c256_i64, %c1_i64] : <f16>, <64x32xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16>
    %2 = scf.for %arg3 = %c0_i32 to %c256_i32 step %c32_i32 iter_args(%arg4 = %cst_0) -> (tensor<64x64xf32>)  : i32 {
      %12 = tt.descriptor_load %0[%c0_i32, %arg3] : !tt.tensordesc<64x32xf16> -> tensor<64x32xf16>
      %13 = tt.descriptor_load %1[%arg3, %c0_i32] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16>
      %14 = tt.dot %12, %13, %arg4, inputPrecision = tf32 : tensor<64x32xf16> * tensor<32x64xf16> -> tensor<64x64xf32>
      scf.yield %14 : tensor<64x64xf32>
    } {tt.warp_specialize}
    %3 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
    %4 = tt.expand_dims %3 {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %5 = arith.muli %4, %cst : tensor<64x1xi32>
    %6 = tt.expand_dims %3 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %7 = tt.broadcast %5 : tensor<64x1xi32> -> tensor<64x64xi32>
    %8 = tt.broadcast %6 : tensor<1x64xi32> -> tensor<64x64xi32>
    %9 = arith.addi %7, %8 : tensor<64x64xi32>
    %10 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
    %11 = tt.addptr %10, %9 : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
    tt.store %11, %2 : tensor<64x64x!tt.ptr<f32>>
    tt.return
  }
}
