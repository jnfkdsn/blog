module {
  tt.func public @write_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<65> : tensor<1x32xi64>
    %cst_0 = arith.constant dense<0> : tensor<1x32xi64>
    %cst_1 = arith.constant dense<35> : tensor<32x1xi64>
    %cst_2 = arith.constant dense<0> : tensor<32x1xi64>
    %cst_3 = arith.constant dense<80> : tensor<32x1xi64>
    %cst_4 = arith.constant dense<64> : tensor<32xi64>
    %cst_5 = arith.constant dense<32> : tensor<32xi64>
    %cst_6 = arith.constant dense<32> : tensor<32x1xi32>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %2 = arith.muli %1, %cst_6 : tensor<32x1xi32>
    %3 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %4 = tt.broadcast %2 : tensor<32x1xi32> -> tensor<32x32xi32>
    %5 = tt.broadcast %3 : tensor<1x32xi32> -> tensor<32x32xi32>
    %6 = arith.addi %4, %5 : tensor<32x32xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %8 = tt.addptr %7, %6 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %9 = tt.load %8 : tensor<32x32x!tt.ptr<f16>>
    %10 = arith.extsi %0 : tensor<32xi32> to tensor<32xi64>
    %11 = arith.addi %10, %cst_5 : tensor<32xi64>
    %12 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
    %13 = arith.addi %10, %cst_4 : tensor<32xi64>
    %14 = tt.expand_dims %13 {axis = 0 : i32} : tensor<32xi64> -> tensor<1x32xi64>
    %15 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %16 = arith.muli %12, %cst_3 : tensor<32x1xi64>
    %17 = tt.broadcast %16 : tensor<32x1xi64> -> tensor<32x32xi64>
    %18 = tt.addptr %15, %17 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
    %19 = tt.broadcast %14 : tensor<1x32xi64> -> tensor<32x32xi64>
    %20 = tt.addptr %18, %19 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
    %21 = arith.cmpi sge, %12, %cst_2 : tensor<32x1xi64>
    %22 = arith.cmpi slt, %12, %cst_1 : tensor<32x1xi64>
    %23 = arith.andi %21, %22 : tensor<32x1xi1>
    %24 = tt.broadcast %23 : tensor<32x1xi1> -> tensor<32x32xi1>
    %25 = arith.cmpi sge, %14, %cst_0 : tensor<1x32xi64>
    %26 = arith.cmpi slt, %14, %cst : tensor<1x32xi64>
    %27 = arith.andi %25, %26 : tensor<1x32xi1>
    %28 = tt.broadcast %27 : tensor<1x32xi1> -> tensor<32x32xi1>
    %29 = arith.andi %24, %28 : tensor<32x32xi1>
    tt.store %20, %9, %29 : tensor<32x32x!tt.ptr<f16>>
    tt.return
  }
}

