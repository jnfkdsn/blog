module {
  tt.func public @write_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c64_i32 = arith.constant 64 : i32
    %c1_i64 = arith.constant 1 : i64
    %c80_i64 = arith.constant 80 : i64
    %c65_i32 = arith.constant 65 : i32
    %c35_i32 = arith.constant 35 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst : tensor<32x1xi32>
    %3 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %4 = tt.broadcast %2 : tensor<32x1xi32> -> tensor<32x32xi32>
    %5 = tt.broadcast %3 : tensor<1x32xi32> -> tensor<32x32xi32>
    %6 = arith.addi %4, %5 : tensor<32x32xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %8 = tt.addptr %7, %6 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %9 = tt.load %8 : tensor<32x32x!tt.ptr<f16>>
    %10 = tt.make_tensor_descriptor %arg1, [%c35_i32, %c65_i32], [%c80_i64, %c1_i64] : <f16>, <32x32xf16>
    tt.descriptor_store %10[%c32_i32, %c64_i32], %9 : !tt.tensordesc<32x32xf16>, tensor<32x32xf16>
    tt.return
  }
}
