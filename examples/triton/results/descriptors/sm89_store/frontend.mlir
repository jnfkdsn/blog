module {
  tt.func public @write_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c32_i32 = arith.constant 32 : i32
    %c32_i32_0 = arith.constant 32 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %2 = arith.extsi %1 : tensor<32x1xi32> to tensor<32x1xi64>
    %3 = arith.extsi %cst : tensor<32x1xi32> to tensor<32x1xi64>
    %4 = arith.muli %2, %3 : tensor<32x1xi64>
    %c2147483647_i64 = arith.constant 2147483647 : i64
    %c-2147483648_i64 = arith.constant -2147483648 : i64
    %cst_1 = arith.constant dense<2147483647> : tensor<32x1xi64>
    %5 = arith.cmpi sle, %4, %cst_1 : tensor<32x1xi64>
    %cst_2 = arith.constant dense<-2147483648> : tensor<32x1xi64>
    %6 = arith.cmpi sge, %4, %cst_2 : tensor<32x1xi64>
    %7 = arith.andi %5, %6 : tensor<32x1xi1>
    %8 = arith.muli %1, %cst : tensor<32x1xi32>
    %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %10 = tt.expand_dims %9 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %11 = tt.broadcast %8 : tensor<32x1xi32> -> tensor<32x32xi32>
    %12 = tt.broadcast %10 : tensor<1x32xi32> -> tensor<32x32xi32>
    %13 = arith.extsi %11 : tensor<32x32xi32> to tensor<32x32xi64>
    %14 = arith.extsi %12 : tensor<32x32xi32> to tensor<32x32xi64>
    %15 = arith.addi %13, %14 : tensor<32x32xi64>
    %c2147483647_i64_3 = arith.constant 2147483647 : i64
    %c-2147483648_i64_4 = arith.constant -2147483648 : i64
    %cst_5 = arith.constant dense<2147483647> : tensor<32x32xi64>
    %16 = arith.cmpi sle, %15, %cst_5 : tensor<32x32xi64>
    %cst_6 = arith.constant dense<-2147483648> : tensor<32x32xi64>
    %17 = arith.cmpi sge, %15, %cst_6 : tensor<32x32xi64>
    %18 = arith.andi %16, %17 : tensor<32x32xi1>
    %19 = arith.addi %11, %12 : tensor<32x32xi32>
    %20 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %21 = tt.addptr %20, %19 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %22 = tt.load %21 : tensor<32x32x!tt.ptr<f16>>
    %c35_i32 = arith.constant 35 : i32
    %c65_i32 = arith.constant 65 : i32
    %c80_i64 = arith.constant 80 : i64
    %c1_i64 = arith.constant 1 : i64
    %23 = tt.make_tensor_descriptor %arg1, [%c35_i32, %c65_i32], [%c80_i64, %c1_i64] : <f16>, <32x32xf16>
    %c32_i32_7 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    tt.descriptor_store %23[%c32_i32_7, %c64_i32], %22 : !tt.tensordesc<32x32xf16>, tensor<32x32xf16>
    tt.return
  }
}
