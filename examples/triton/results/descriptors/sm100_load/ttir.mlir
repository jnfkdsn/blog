module {
  tt.func public @read_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c35_i32 = arith.constant 35 : i32
    %c65_i32 = arith.constant 65 : i32
    %c80_i64 = arith.constant 80 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c35_i32, %c65_i32], [%c80_i64, %c1_i64] : <f16>, <32x32xf16>
    %1 = tt.descriptor_load %0[%c32_i32, %c64_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %4 = arith.muli %3, %cst : tensor<32x1xi32>
    %5 = tt.expand_dims %2 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %6 = tt.broadcast %4 : tensor<32x1xi32> -> tensor<32x32xi32>
    %7 = tt.broadcast %5 : tensor<1x32xi32> -> tensor<32x32xi32>
    %8 = arith.addi %6, %7 : tensor<32x32xi32>
    %9 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %10 = tt.addptr %9, %8 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    tt.store %10, %1 : tensor<32x32x!tt.ptr<f16>>
    tt.return
  }
}
