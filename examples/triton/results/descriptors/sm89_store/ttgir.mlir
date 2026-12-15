#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @write_tile(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<32> : tensor<32x1xi32, #blocked>
    %cst_0 = arith.constant dense<32> : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_1 = arith.constant dense<64> : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %cst_2 = arith.constant dense<80> : tensor<32x1xi64, #blocked>
    %cst_3 = arith.constant dense<0> : tensor<32x1xi64, #blocked>
    %cst_4 = arith.constant dense<35> : tensor<32x1xi64, #blocked>
    %cst_5 = arith.constant dense<0> : tensor<1x32xi64, #blocked>
    %cst_6 = arith.constant dense<65> : tensor<1x32xi64, #blocked>
    %0 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %1 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %3 = arith.muli %2, %cst : tensor<32x1xi32, #blocked>
    %4 = tt.expand_dims %1 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %5 = tt.broadcast %3 : tensor<32x1xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %6 = tt.broadcast %4 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %7 = arith.addi %5, %6 : tensor<32x32xi32, #blocked>
    %8 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %9 = tt.addptr %8, %7 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
    %10 = tt.load %9 : tensor<32x32x!tt.ptr<f16>, #blocked>
    %11 = arith.extsi %0 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> to tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %12 = arith.extsi %1 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> to tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %13 = arith.addi %11, %cst_0 : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>>
    %14 = tt.expand_dims %13 {axis = 1 : i32} : tensor<32xi64, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi64, #blocked>
    %15 = arith.addi %12, %cst_1 : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>>
    %16 = tt.expand_dims %15 {axis = 0 : i32} : tensor<32xi64, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi64, #blocked>
    %17 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %18 = arith.muli %14, %cst_2 : tensor<32x1xi64, #blocked>
    %19 = tt.broadcast %18 : tensor<32x1xi64, #blocked> -> tensor<32x32xi64, #blocked>
    %20 = tt.broadcast %16 : tensor<1x32xi64, #blocked> -> tensor<32x32xi64, #blocked>
    %21 = arith.addi %19, %20 : tensor<32x32xi64, #blocked>
    %22 = tt.addptr %17, %21 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi64, #blocked>
    %23 = arith.cmpi sge, %14, %cst_3 : tensor<32x1xi64, #blocked>
    %24 = arith.cmpi slt, %14, %cst_4 : tensor<32x1xi64, #blocked>
    %25 = arith.andi %23, %24 : tensor<32x1xi1, #blocked>
    %26 = tt.broadcast %25 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %27 = arith.cmpi sge, %16, %cst_5 : tensor<1x32xi64, #blocked>
    %28 = arith.cmpi slt, %16, %cst_6 : tensor<1x32xi64, #blocked>
    %29 = arith.andi %27, %28 : tensor<1x32xi1, #blocked>
    %30 = tt.broadcast %29 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %31 = arith.andi %26, %30 : tensor<32x32xi1, #blocked>
    tt.store %22, %10, %31 : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
