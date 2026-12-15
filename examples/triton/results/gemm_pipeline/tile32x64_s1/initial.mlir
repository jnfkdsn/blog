#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked6 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked1>
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<128> : tensor<1x64xi32, #blocked>
    %cst_2 = arith.constant dense<128> : tensor<1x32xi32, #blocked1>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32, #blocked2>
    %cst_4 = arith.constant dense<128> : tensor<32x1xi32, #blocked2>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked3>
    %3 = tt.splat %1 : i32 -> tensor<32xi32, #blocked3>
    %4 = arith.addi %3, %2 : tensor<32xi32, #blocked3>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c64_i32 : i32
    %7 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked3>
    %8 = tt.splat %6 : i32 -> tensor<64xi32, #blocked3>
    %9 = arith.addi %8, %7 : tensor<64xi32, #blocked3>
    %10 = scf.for %arg4 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg5 = %cst_5) -> (tensor<32x64xf32, #blocked>)  : i32 {
      %30 = tt.splat %arg4 : i32 -> tensor<32xi32, #blocked3>
      %31 = arith.addi %30, %2 : tensor<32xi32, #blocked3>
      %32 = ttg.convert_layout %4 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %33 = tt.expand_dims %32 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %34 = ttg.convert_layout %33 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked2>
      %35 = arith.muli %34, %cst_4 : tensor<32x1xi32, #blocked2>
      %36 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %37 = tt.addptr %36, %35 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %38 = ttg.convert_layout %31 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %39 = tt.expand_dims %38 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x32xi32, #blocked5>
      %40 = ttg.convert_layout %39 : tensor<1x32xi32, #blocked5> -> tensor<1x32xi32, #blocked1>
      %41 = tt.broadcast %37 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
      %42 = ttg.convert_layout %41 : tensor<32x32x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked1>
      %43 = tt.broadcast %40 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
      %44 = tt.addptr %42, %43 : tensor<32x32x!tt.ptr<f16>, #blocked1>, tensor<32x32xi32, #blocked1>
      %45 = arith.cmpi slt, %34, %cst_3 : tensor<32x1xi32, #blocked2>
      %46 = arith.cmpi slt, %40, %cst_2 : tensor<1x32xi32, #blocked1>
      %47 = tt.broadcast %45 : tensor<32x1xi1, #blocked2> -> tensor<32x32xi1, #blocked2>
      %48 = ttg.convert_layout %47 : tensor<32x32xi1, #blocked2> -> tensor<32x32xi1, #blocked1>
      %49 = tt.broadcast %46 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
      %50 = arith.andi %48, %49 : tensor<32x32xi1, #blocked1>
      %51 = tt.load %44, %50, %cst_0 : tensor<32x32x!tt.ptr<f16>, #blocked1>
      %52 = ttg.convert_layout %31 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
      %53 = tt.expand_dims %52 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
      %54 = ttg.convert_layout %53 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked2>
      %55 = arith.muli %54, %cst_4 : tensor<32x1xi32, #blocked2>
      %56 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked2>
      %57 = tt.addptr %56, %55 : tensor<32x1x!tt.ptr<f16>, #blocked2>, tensor<32x1xi32, #blocked2>
      %58 = ttg.convert_layout %9 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
      %59 = tt.expand_dims %58 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xi32, #blocked5>
      %60 = ttg.convert_layout %59 : tensor<1x64xi32, #blocked5> -> tensor<1x64xi32, #blocked>
      %61 = tt.broadcast %57 : tensor<32x1x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked2>
      %62 = ttg.convert_layout %61 : tensor<32x64x!tt.ptr<f16>, #blocked2> -> tensor<32x64x!tt.ptr<f16>, #blocked>
      %63 = tt.broadcast %60 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
      %64 = tt.addptr %62, %63 : tensor<32x64x!tt.ptr<f16>, #blocked>, tensor<32x64xi32, #blocked>
      %65 = arith.cmpi slt, %54, %cst_4 : tensor<32x1xi32, #blocked2>
      %66 = arith.cmpi slt, %60, %cst_1 : tensor<1x64xi32, #blocked>
      %67 = tt.broadcast %65 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
      %68 = ttg.convert_layout %67 : tensor<32x64xi1, #blocked2> -> tensor<32x64xi1, #blocked>
      %69 = tt.broadcast %66 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
      %70 = arith.andi %68, %69 : tensor<32x64xi1, #blocked>
      %71 = tt.load %64, %70, %cst : tensor<32x64x!tt.ptr<f16>, #blocked>
      %72 = ttg.convert_layout %51 : tensor<32x32xf16, #blocked1> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>>
      %73 = ttg.convert_layout %71 : tensor<32x64xf16, #blocked> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>>
      %74 = ttg.convert_layout %arg5 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked6>
      %75 = tt.dot %72, %73, %74, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked6}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked6}>> -> tensor<32x64xf32, #blocked6>
      %76 = ttg.convert_layout %75 : tensor<32x64xf32, #blocked6> -> tensor<32x64xf32, #blocked>
      scf.yield %76 : tensor<32x64xf32, #blocked>
    }
    %11 = ttg.convert_layout %4 : tensor<32xi32, #blocked3> -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>>
    %12 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked4}>> -> tensor<32x1xi32, #blocked4>
    %13 = ttg.convert_layout %12 : tensor<32x1xi32, #blocked4> -> tensor<32x1xi32, #blocked2>
    %14 = arith.muli %13, %cst_4 : tensor<32x1xi32, #blocked2>
    %15 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %16 = tt.addptr %15, %14 : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %17 = ttg.convert_layout %9 : tensor<64xi32, #blocked3> -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>>
    %18 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked5}>> -> tensor<1x64xi32, #blocked5>
    %19 = ttg.convert_layout %18 : tensor<1x64xi32, #blocked5> -> tensor<1x64xi32, #blocked>
    %20 = tt.broadcast %16 : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked2>
    %21 = ttg.convert_layout %20 : tensor<32x64x!tt.ptr<f32>, #blocked2> -> tensor<32x64x!tt.ptr<f32>, #blocked>
    %22 = tt.broadcast %19 : tensor<1x64xi32, #blocked> -> tensor<32x64xi32, #blocked>
    %23 = tt.addptr %21, %22 : tensor<32x64x!tt.ptr<f32>, #blocked>, tensor<32x64xi32, #blocked>
    %24 = arith.cmpi slt, %13, %cst_3 : tensor<32x1xi32, #blocked2>
    %25 = arith.cmpi slt, %19, %cst_1 : tensor<1x64xi32, #blocked>
    %26 = tt.broadcast %24 : tensor<32x1xi1, #blocked2> -> tensor<32x64xi1, #blocked2>
    %27 = ttg.convert_layout %26 : tensor<32x64xi1, #blocked2> -> tensor<32x64xi1, #blocked>
    %28 = tt.broadcast %25 : tensor<1x64xi1, #blocked> -> tensor<32x64xi1, #blocked>
    %29 = arith.andi %27, %28 : tensor<32x64xi1, #blocked>
    tt.store %23, %10, %29 : tensor<32x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

