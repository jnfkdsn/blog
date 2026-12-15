#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gemm(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i64 = arith.constant 128 : i64
    %c128_i32 = arith.constant 128 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %cst_0 = arith.constant dense<64> : tensor<32x1xi32, #blocked1>
    %0 = tt.make_tensor_descriptor %arg0, [%c32_i32, %c128_i32], [%c128_i64, %c1_i64] : <f16>, <32x32xf16>
    %1 = tt.make_tensor_descriptor %arg1, [%c128_i32, %c64_i32], [%c64_i64, %c1_i64] : <f16>, <32x64xf16>
    %2 = scf.for %arg3 = %c0_i32 to %c128_i32 step %c32_i32 iter_args(%arg4 = %cst) -> (tensor<32x64xf32, #blocked>)  : i32 {
      %14 = tt.descriptor_load %0[%c0_i32, %arg3] : !tt.tensordesc<32x32xf16> -> tensor<32x32xf16, #blocked2>
      %15 = tt.descriptor_load %1[%arg3, %c0_i32] : !tt.tensordesc<32x64xf16> -> tensor<32x64xf16, #blocked3>
      %16 = ttg.convert_layout %14 : tensor<32x32xf16, #blocked2> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %17 = ttg.convert_layout %15 : tensor<32x64xf16, #blocked3> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %18 = ttg.convert_layout %arg4 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #mma>
      %19 = ttg.convert_layout %16 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %20 = ttg.convert_layout %17 : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %21 = tt.dot %19, %20, %18, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      %22 = ttg.convert_layout %21 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked>
      scf.yield %22 : tensor<32x64xf32, #blocked>
    }
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %4 = tt.expand_dims %3 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %5 = arith.muli %4, %cst_0 : tensor<32x1xi32, #blocked1>
    %6 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %7 = tt.expand_dims %6 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
    %8 = tt.broadcast %5 : tensor<32x1xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %9 = tt.broadcast %7 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
    %10 = arith.addi %8, %9 : tensor<32x64xi32, #blocked1>
    %11 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
    %12 = tt.addptr %11, %10 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
    %13 = ttg.convert_layout %2 : tensor<32x64xf32, #blocked> -> tensor<32x64xf32, #blocked1>
    tt.store %12, %13 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

