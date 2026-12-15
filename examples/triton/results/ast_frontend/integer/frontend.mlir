module {
  tt.func public @increment(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: i32) attributes {noinline = false} {
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.splat %arg0 : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %3 = tt.splat %arg2 : i32 -> tensor<8xi32>
    %4 = arith.cmpi slt, %0, %3 : tensor<8xi32>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0> : tensor<8xi32>
    %5 = tt.load %2, %4, %cst : tensor<8x!tt.ptr<i32>>
    %c1_i32 = arith.constant 1 : i32
    %c1_i32_0 = arith.constant 1 : i32
    %cst_1 = arith.constant dense<1> : tensor<8xi32>
    %6 = arith.extsi %5 : tensor<8xi32> to tensor<8xi64>
    %7 = arith.extsi %cst_1 : tensor<8xi32> to tensor<8xi64>
    %8 = arith.addi %6, %7 : tensor<8xi64>
    %c2147483647_i64 = arith.constant 2147483647 : i64
    %c-2147483648_i64 = arith.constant -2147483648 : i64
    %cst_2 = arith.constant dense<2147483647> : tensor<8xi64>
    %9 = arith.cmpi sle, %8, %cst_2 : tensor<8xi64>
    %cst_3 = arith.constant dense<-2147483648> : tensor<8xi64>
    %10 = arith.cmpi sge, %8, %cst_3 : tensor<8xi64>
    %11 = arith.andi %9, %10 : tensor<8xi1>
    %12 = arith.addi %5, %cst_1 : tensor<8xi32>
    %13 = tt.splat %arg1 : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %14 = tt.addptr %13, %0 : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %15 = tt.splat %arg2 : i32 -> tensor<8xi32>
    %16 = arith.cmpi slt, %0, %15 : tensor<8xi32>
    tt.store %14, %12, %16 : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}

