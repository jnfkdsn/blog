#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x128xf16, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<64x32xf16, #blocked1>
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<128> : tensor<1x128xi32, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_3 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_4 = arith.constant dense<64> : tensor<64x1xi32, #blocked2>
    %cst_5 = arith.constant dense<128> : tensor<64x1xi32, #blocked2>
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<64x128xf32, #blocked>
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c64_i32 : i32
    %2 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked3>
    %3 = tt.splat %1 : i32 -> tensor<64xi32, #blocked3>
    %4 = arith.addi %3, %2 : tensor<64xi32, #blocked3>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c128_i32 : i32
    %7 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked3>
    %8 = tt.splat %6 : i32 -> tensor<128xi32, #blocked3>
    %9 = arith.addi %8, %7 : tensor<128xi32, #blocked3>
    %10 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked3>
    %11 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_6) -> (tensor<64x128xf32, #blocked>)  : i32 {
      %31 = tt.splat %arg4 : i32 -> tensor<32xi32, #blocked3>
      %32 = arith.addi %31, %10 : tensor<32xi32, #blocked3>
      %33 = ttg.convert_layout %4 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %34 = tt.expand_dims %33 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<64x1xi32, #blocked4>
      %35 = ttg.convert_layout %34 : tensor<64x1xi32, #blocked4> -> tensor<64x1xi32, #blocked2>
      %36 = arith.muli %35, %cst_5 : tensor<64x1xi32, #blocked2>
      %37 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<64x1x!tt.ptr<f16>, #blocked2>
      %38 = tt.addptr %37, %36 : tensor<64x1x!tt.ptr<f16>, #blocked2>, tensor<64x1xi32, #blocked2>
      %39 = ttg.convert_layout %32 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %40 = tt.expand_dims %39 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x32xi32, #blocked5>
      %41 = ttg.convert_layout %40 : tensor<1x32xi32, #blocked5> -> tensor<1x32xi32, #blocked1>
      %42 = tt.broadcast %38 : tensor<64x1x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked2>
      %43 = ttg.convert_layout %42 : tensor<64x32x!tt.ptr<f16>, #blocked2> -> tensor<64x32x!tt.ptr<f16>, #blocked1>
      %44 = tt.broadcast %41 : tensor<1x32xi32, #blocked1> -> tensor<64x32xi32, #blocked1>
      %45 = tt.addptr %43, %44 : tensor<64x32x!tt.ptr<f16>, #blocked1>, tensor<64x32xi32, #blocked1>
      %46 = arith.cmpi slt, %35, %cst_4 : tensor<64x1xi32, #blocked2>
      %47 = arith.cmpi slt, %41, %cst_3 : tensor<1x32xi32, #blocked1>
      %48 = tt.broadcast %46 : tensor<64x1xi1, #blocked2> -> tensor<64x32xi1, #blocked2>
      %49 = ttg.convert_layout %48 : tensor<64x32xi1, #blocked2> -> tensor<64x32xi1, #blocked1>
      %50 = tt.broadcast %47 : tensor<1x32xi1, #blocked1> -> tensor<64x32xi1, #blocked1>
      %51 = arith.andi %49, %50 : tensor<64x32xi1, #blocked1>
      %52 = tt.load %45, %51, %cst_0 : tensor<64x32x!tt.ptr<f16>, #blocked1>
      %53 = ttg.convert_layout %32 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %54 = tt.expand_dims %53 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %55 = ttg.convert_layout %54 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked2>
      %56 = arith.muli %55, %cst_2 : tensor<32x1xi32, #blocked2>
      %57 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %58 = tt.addptr %57, %56 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %59 = ttg.convert_layout %9 : tensor<128xi32, #blocked3> -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %60 = tt.expand_dims %59 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x128xi32, #blocked5>
      %61 = ttg.convert_layout %60 : tensor<1x128xi32, #blocked5> -> tensor<1x128xi32, #blocked>
      %62 = tt.broadcast %58 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x128x!tt.ptr<f16>, #blocked2>
      %63 = ttg.convert_layout %62 : tensor<32x128x!tt.ptr<f16>, #blocked2> -> tensor<32x128x!tt.ptr<f16>, #blocked>
      %64 = tt.broadcast %61 : tensor<1x128xi32, #blocked> -> tensor<32x128xi32, #blocked>
      %65 = tt.addptr %63, %64 : tensor<32x128x!tt.ptr<f16>, #blocked>, tensor<32x128xi32, #blocked>
      %66 = arith.cmpi slt, %55, %cst_2 : tensor<32x1xi32, #blocked2>
      %67 = arith.cmpi slt, %61, %cst_1 : tensor<1x128xi32, #blocked>
      %68 = tt.broadcast %66 : tensor<32x1xi1, #blocked2> -> tensor<32x128xi1, #blocked2>
      %69 = ttg.convert_layout %68 : tensor<32x128xi1, #blocked2> -> tensor<32x128xi1, #blocked>
      %70 = tt.broadcast %67 : tensor<1x128xi1, #blocked> -> tensor<32x128xi1, #blocked>
      %71 = arith.andi %69, %70 : tensor<32x128xi1, #blocked>
      %72 = tt.load %65, %71, %cst : tensor<32x128x!tt.ptr<f16>, #blocked>
      %73 = ttg.convert_layout %52 : tensor<64x32xf16, #blocked1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>>
      %74 = ttg.convert_layout %72 : tensor<32x128xf16, #blocked> -> tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>>
      %75 = ttg.convert_layout %arg5 : tensor<64x128xf32, #blocked> -> tensor<64x128xf32, #blocked6>
      %76 = tt.dot %73, %74, %75, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>> * tensor<32x128xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>> -> tensor<64x128xf32, #blocked6>
      %77 = ttg.convert_layout %76 : tensor<64x128xf32, #blocked6> -> tensor<64x128xf32, #blocked>
      scf.yield %77 : tensor<64x128xf32, #blocked>
    }
    %12 = ttg.convert_layout %4 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<64x1xi32, #blocked4>
    %14 = ttg.convert_layout %13 : tensor<64x1xi32, #blocked4> -> tensor<64x1xi32, #blocked2>
    %15 = arith.muli %14, %cst_5 : tensor<64x1xi32, #blocked2>
    %16 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<64x1x!tt.ptr<f32>, #blocked2>
    %17 = tt.addptr %16, %15 : tensor<64x1x!tt.ptr<f32>, #blocked2>, tensor<64x1xi32, #blocked2>
    %18 = ttg.convert_layout %9 : tensor<128xi32, #blocked3> -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
    %19 = tt.expand_dims %18 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x128xi32, #blocked5>
    %20 = ttg.convert_layout %19 : tensor<1x128xi32, #blocked5> -> tensor<1x128xi32, #blocked>
    %21 = tt.broadcast %17 : tensor<64x1x!tt.ptr<f32>, #blocked2> -> tensor<64x128x!tt.ptr<f32>, #blocked2>
    %22 = ttg.convert_layout %21 : tensor<64x128x!tt.ptr<f32>, #blocked2> -> tensor<64x128x!tt.ptr<f32>, #blocked>
    %23 = tt.broadcast %20 : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
    %24 = tt.addptr %22, %23 : tensor<64x128x!tt.ptr<f32>, #blocked>, tensor<64x128xi32, #blocked>
    %25 = arith.cmpi slt, %14, %cst_4 : tensor<64x1xi32, #blocked2>
    %26 = arith.cmpi slt, %20, %cst_1 : tensor<1x128xi32, #blocked>
    %27 = tt.broadcast %25 : tensor<64x1xi1, #blocked2> -> tensor<64x128xi1, #blocked2>
    %28 = ttg.convert_layout %27 : tensor<64x128xi1, #blocked2> -> tensor<64x128xi1, #blocked>
    %29 = tt.broadcast %26 : tensor<1x128xi1, #blocked> -> tensor<64x128xi1, #blocked>
    %30 = arith.andi %28, %29 : tensor<64x128xi1, #blocked>
    tt.store %24, %11, %30 : tensor<64x128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

