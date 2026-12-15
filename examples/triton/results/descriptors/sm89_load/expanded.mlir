module {
  tt.func public @read_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<65> : tensor<1x32xi64>
    %cst_0 = arith.constant dense<0> : tensor<1x32xi64>
    %cst_1 = arith.constant dense<35> : tensor<32x1xi64>
    %cst_2 = arith.constant dense<0> : tensor<32x1xi64>
    %cst_3 = arith.constant dense<80> : tensor<32x1xi64>
    %cst_4 = arith.constant dense<64> : tensor<32xi64>
    %cst_5 = arith.constant dense<32> : tensor<32x1xi32>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_7 = arith.constant dense<32> : tensor<32xi64>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %1 = arith.extsi %0 : tensor<32xi32> to tensor<32xi64>
    %2 = arith.addi %1, %cst_7 : tensor<32xi64>
    %3 = tt.expand_dims %2 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
    %4 = arith.addi %1, %cst_4 : tensor<32xi64>
    %5 = tt.expand_dims %4 {axis = 0 : i32} : tensor<32xi64> -> tensor<1x32xi64>
    %6 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %7 = arith.muli %3, %cst_3 : tensor<32x1xi64>
    %8 = tt.broadcast %7 : tensor<32x1xi64> -> tensor<32x32xi64>
    %9 = tt.addptr %6, %8 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
    %10 = tt.broadcast %5 : tensor<1x32xi64> -> tensor<32x32xi64>
    %11 = tt.addptr %9, %10 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi64>
    %12 = arith.cmpi sge, %3, %cst_2 : tensor<32x1xi64>
    %13 = arith.cmpi slt, %3, %cst_1 : tensor<32x1xi64>
    %14 = arith.andi %12, %13 : tensor<32x1xi1>
    %15 = tt.broadcast %14 : tensor<32x1xi1> -> tensor<32x32xi1>
    %16 = arith.cmpi sge, %5, %cst_0 : tensor<1x32xi64>
    %17 = arith.cmpi slt, %5, %cst : tensor<1x32xi64>
    %18 = arith.andi %16, %17 : tensor<1x32xi1>
    %19 = tt.broadcast %18 : tensor<1x32xi1> -> tensor<32x32xi1>
    %20 = arith.andi %15, %19 : tensor<32x32xi1>
    %21 = tt.load %11, %20, %cst_6 : tensor<32x32x!tt.ptr<f16>>
    %22 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %23 = arith.muli %22, %cst_5 : tensor<32x1xi32>
    %24 = tt.expand_dims %0 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %25 = tt.broadcast %23 : tensor<32x1xi32> -> tensor<32x32xi32>
    %26 = tt.broadcast %24 : tensor<1x32xi32> -> tensor<32x32xi32>
    %27 = arith.addi %25, %26 : tensor<32x32xi32>
    %28 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %29 = tt.addptr %28, %27 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    tt.store %29, %21 : tensor<32x32x!tt.ptr<f16>>
    tt.return
  }
}

