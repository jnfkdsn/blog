#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @copy(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32) attributes {noinline = false} {
    %0 = tt.get_program_id x : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i32_0 = arith.constant 128 : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.extsi %c128_i32_0 : i32 to i64
    %3 = arith.muli %1, %2 : i64
    %c2147483647_i64 = arith.constant 2147483647 : i64
    %c-2147483648_i64 = arith.constant -2147483648 : i64
    %4 = arith.cmpi sle, %3, %c2147483647_i64 : i64
    %5 = arith.cmpi sge, %3, %c-2147483648_i64 : i64
    %6 = arith.andi %4, %5 : i1
    %7 = arith.muli %0, %c128_i32_0 : i32
    %8 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked>
    %9 = tt.splat %7 : i32 -> tensor<128xi32, #blocked>
    %10 = arith.extsi %9 : tensor<128xi32, #blocked> to tensor<128xi64, #blocked>
    %11 = arith.extsi %8 : tensor<128xi32, #blocked> to tensor<128xi64, #blocked>
    %12 = arith.addi %10, %11 : tensor<128xi64, #blocked>
    %c2147483647_i64_1 = arith.constant 2147483647 : i64
    %c-2147483648_i64_2 = arith.constant -2147483648 : i64
    %cst = arith.constant dense<2147483647> : tensor<128xi64, #blocked>
    %13 = arith.cmpi sle, %12, %cst : tensor<128xi64, #blocked>
    %cst_3 = arith.constant dense<-2147483648> : tensor<128xi64, #blocked>
    %14 = arith.cmpi sge, %12, %cst_3 : tensor<128xi64, #blocked>
    %15 = arith.andi %13, %14 : tensor<128xi1, #blocked>
    %16 = arith.addi %9, %8 : tensor<128xi32, #blocked>
    %17 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %18 = tt.addptr %17, %16 : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %19 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked>
    %20 = arith.cmpi slt, %16, %19 : tensor<128xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %cst_4 = arith.constant dense<0> : tensor<128xi32, #blocked>
    %21 = arith.sitofp %cst_4 : tensor<128xi32, #blocked> to tensor<128xf32, #blocked>
    %22 = tt.load %18, %20, %21 : tensor<128x!tt.ptr<f32>, #blocked>
    %23 = ttg.convert_layout %22 : tensor<128xf32, #blocked> -> tensor<128xf32, #blocked1>
    %24 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %25 = tt.splat %7 : i32 -> tensor<128xi32, #blocked1>
    %26 = arith.extsi %25 : tensor<128xi32, #blocked1> to tensor<128xi64, #blocked1>
    %27 = arith.extsi %24 : tensor<128xi32, #blocked1> to tensor<128xi64, #blocked1>
    %28 = arith.addi %26, %27 : tensor<128xi64, #blocked1>
    %c2147483647_i64_5 = arith.constant 2147483647 : i64
    %c-2147483648_i64_6 = arith.constant -2147483648 : i64
    %cst_7 = arith.constant dense<2147483647> : tensor<128xi64, #blocked1>
    %29 = arith.cmpi sle, %28, %cst_7 : tensor<128xi64, #blocked1>
    %cst_8 = arith.constant dense<-2147483648> : tensor<128xi64, #blocked1>
    %30 = arith.cmpi sge, %28, %cst_8 : tensor<128xi64, #blocked1>
    %31 = arith.andi %29, %30 : tensor<128xi1, #blocked1>
    %32 = arith.addi %25, %24 : tensor<128xi32, #blocked1>
    %33 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked1>
    %34 = tt.addptr %33, %32 : tensor<128x!tt.ptr<f32>, #blocked1>, tensor<128xi32, #blocked1>
    %35 = tt.splat %arg2 : i32 -> tensor<128xi32, #blocked1>
    %36 = arith.cmpi slt, %32, %35 : tensor<128xi32, #blocked1>
    tt.store %34, %23, %36 : tensor<128x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

