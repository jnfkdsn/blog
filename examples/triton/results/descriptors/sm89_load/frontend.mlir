module {
  tt.func public @read_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c35_i32 = arith.constant 35 : i32
    %c65_i32 = arith.constant 65 : i32
    %c80_i64 = arith.constant 80 : i64
    %c1_i64 = arith.constant 1 : i64
    %0 = tt.make_tensor_descriptor %arg0, [%c35_i32, %c65_i32], [%c80_i64, %c1_i64] : <f16>, <32x32xf16>
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %1 = tt.descriptor_load %0[%c32_i32, %c64_i32] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16>
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c32_i32_0 = arith.constant 32 : i32
    %c32_i32_1 = arith.constant 32 : i32
    %cst = arith.constant dense<32> : tensor<32x1xi32>
    %4 = arith.extsi %3 : tensor<32x1xi32> to tensor<32x1xi64>
    %5 = arith.extsi %cst : tensor<32x1xi32> to tensor<32x1xi64>
    %6 = arith.muli %4, %5 : tensor<32x1xi64>
    %c2147483647_i64 = arith.constant 2147483647 : i64
    %c-2147483648_i64 = arith.constant -2147483648 : i64
    %cst_2 = arith.constant dense<2147483647> : tensor<32x1xi64>
    %7 = arith.cmpi sle, %6, %cst_2 : tensor<32x1xi64>
    %cst_3 = arith.constant dense<-2147483648> : tensor<32x1xi64>
    %8 = arith.cmpi sge, %6, %cst_3 : tensor<32x1xi64>
    %9 = arith.andi %7, %8 : tensor<32x1xi1>
    %10 = arith.muli %3, %cst : tensor<32x1xi32>
    %11 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %12 = tt.expand_dims %11 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %13 = tt.broadcast %10 : tensor<32x1xi32> -> tensor<32x32xi32>
    %14 = tt.broadcast %12 : tensor<1x32xi32> -> tensor<32x32xi32>
    %15 = arith.extsi %13 : tensor<32x32xi32> to tensor<32x32xi64>
    %16 = arith.extsi %14 : tensor<32x32xi32> to tensor<32x32xi64>
    %17 = arith.addi %15, %16 : tensor<32x32xi64>
    %c2147483647_i64_4 = arith.constant 2147483647 : i64
    %c-2147483648_i64_5 = arith.constant -2147483648 : i64
    %cst_6 = arith.constant dense<2147483647> : tensor<32x32xi64>
    %18 = arith.cmpi sle, %17, %cst_6 : tensor<32x32xi64>
    %cst_7 = arith.constant dense<-2147483648> : tensor<32x32xi64>
    %19 = arith.cmpi sge, %17, %cst_7 : tensor<32x32xi64>
    %20 = arith.andi %18, %19 : tensor<32x32xi1>
    %21 = arith.addi %13, %14 : tensor<32x32xi32>
    %22 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %23 = tt.addptr %22, %21 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    tt.store %23, %1 : tensor<32x32x!tt.ptr<f16>>
    tt.return
  }
}
