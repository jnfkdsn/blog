#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @read_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_1 = arith.constant dense<64> : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_2 = arith.constant dense<80> : tensor<32x1xi64, #blocked>
    %cst_3 = arith.constant dense<0> : tensor<32x1xi64, #blocked>
    %cst_4 = arith.constant dense<35> : tensor<32x1xi64, #blocked>
    %cst_5 = arith.constant dense<0> : tensor<1x32xi64, #blocked>
    %cst_6 = arith.constant dense<65> : tensor<1x32xi64, #blocked>
    %cst_7 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = arith.extsi %0 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> to tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = arith.extsi %1 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %4 = arith.addi %2, %cst : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi64, #blocked>
    %6 = arith.addi %3, %cst_1 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %7 = tt.expand_dims %6 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi64, #blocked>
    %8 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %9 = arith.muli %5, %cst_2 : tensor<32x1xi64, #blocked>
    %10 = tt.broadcast %9 : tensor<32x1xi64, #blocked> -> tensor<32x32xi64, #blocked>
    %11 = tt.broadcast %7 : tensor<1x32xi64, #blocked> -> tensor<32x32xi64, #blocked>
    %12 = arith.addi %10, %11 : tensor<32x32xi64, #blocked>
    %13 = tt.addptr %8, %12 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi64, #blocked>
    %14 = arith.cmpi sge, %5, %cst_3 : tensor<32x1xi64, #blocked>
    %15 = arith.cmpi slt, %5, %cst_4 : tensor<32x1xi64, #blocked>
    %16 = arith.andi %14, %15 : tensor<32x1xi1, #blocked>
    %17 = tt.broadcast %16 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %18 = arith.cmpi sge, %7, %cst_5 : tensor<1x32xi64, #blocked>
    %19 = arith.cmpi slt, %7, %cst_6 : tensor<1x32xi64, #blocked>
    %20 = arith.andi %18, %19 : tensor<1x32xi1, #blocked>
    %21 = tt.broadcast %20 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %22 = arith.andi %17, %21 : tensor<32x32xi1, #blocked>
    %23 = tt.load %13, %22, %cst_7 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %24 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %25 = arith.muli %24, %cst_0 : tensor<32x1xi32, #blocked>
    %26 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %27 = tt.broadcast %25 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %28 = tt.broadcast %26 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %29 = arith.addi %27, %28 : tensor<32x32xi32, #blocked>
    %30 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %31 = tt.addptr %30, %29 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    tt.store %31, %23 : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
