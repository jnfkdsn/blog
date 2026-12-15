#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
    %c96_i32 = arith.constant 96 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<65> : tensor<1x32xi32, #blocked>
    %c5_i32 = arith.constant 5 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %c33153_i32 = arith.constant 33153 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32x64xf16, #blocked1>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32x32xf16, #blocked>
    %c25_i32 = arith.constant 25 : i32
    %cst_3 = arith.constant dense<257> : tensor<1x64xi32, #blocked1>
    %cst_4 = arith.constant dense<257> : tensor<32x1xi32, #blocked1>
    %cst_5 = arith.constant dense<129> : tensor<32x1xi32, #blocked>
    %cst_6 = arith.constant dense<129> : tensor<32x1xi32, #blocked1>
    %cst_7 = arith.constant dense<65> : tensor<32x1xi32, #blocked>
    %cst_8 = arith.constant dense<65> : tensor<32x1xi32, #blocked1>
    %0 = tt.get_program_id y : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    %3 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %7 = arith.muli %0, %c96_i32 : i32
    %8 = arith.addi %0, %c1_i32 : i32
    %9 = arith.muli %8, %c96_i32 : i32
    %10 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked>
    %11 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>, #blocked1>
    %12 = arith.muli %0, %c33153_i32 : i32
    %13 = tt.addptr %arg2, %12 : !tt.ptr<f32>, i32
    %14 = tt.splat %13 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    scf.for %arg3 = %1 to %c25_i32 step %2  : i32 {
      %15 = arith.divsi %arg3, %c5_i32 : i32
      %16 = arith.subi %c5_i32, %15 : i32
      %17 = arith.minsi %16, %c1_i32 : i32
      %18 = arith.remsi %arg3, %c5_i32 : i32
      %19 = arith.remsi %18, %17 : i32
      %20 = arith.addi %15, %19 : i32
      %21 = arith.divsi %18, %17 : i32
      %22 = arith.muli %20, %c32_i32 : i32
      %23 = tt.splat %22 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %24 = tt.splat %22 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %25 = arith.addi %23, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %26 = arith.addi %24, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %27 = arith.muli %21, %c64_i32 : i32
      %28 = tt.splat %27 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %29 = arith.addi %28, %6 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %30 = tt.expand_dims %25 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %31 = arith.muli %30, %cst_7 : tensor<32x1xi32, #blocked>
      %32 = tt.addptr %10, %31 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %33 = tt.broadcast %32 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %34 = arith.cmpi slt, %30, %cst_5 : tensor<32x1xi32, #blocked>
      %35 = tt.broadcast %34 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %36 = tt.expand_dims %29 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
      %37 = tt.broadcast %36 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %38 = arith.cmpi slt, %36, %cst_3 : tensor<1x64xi32, #blocked1>
      %39 = tt.broadcast %38 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %40 = scf.for %arg4 = %7 to %9 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #mma>)  : i32 {
        %50 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %51 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %52 = arith.addi %50, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %53 = arith.addi %51, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %54 = tt.expand_dims %53 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
        %55 = tt.broadcast %54 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
        %56 = tt.addptr %33, %55 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
        %57 = arith.cmpi slt, %54, %cst_0 : tensor<1x32xi32, #blocked>
        %58 = tt.broadcast %57 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
        %59 = arith.andi %35, %58 : tensor<32x32xi1, #blocked>
        %60 = tt.load %56, %59, %cst_2 : tensor<32x32x!tt.ptr<f16>, #blocked>
        %61 = ttg.local_alloc %60 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
        %62 = tt.expand_dims %52 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
        %63 = arith.muli %62, %cst_4 : tensor<32x1xi32, #blocked1>
        %64 = tt.addptr %11, %63 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
        %65 = tt.broadcast %64 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
        %66 = tt.addptr %65, %37 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
        %67 = arith.cmpi slt, %62, %cst_8 : tensor<32x1xi32, #blocked1>
        %68 = tt.broadcast %67 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
        %69 = arith.andi %68, %39 : tensor<32x64xi1, #blocked1>
        %70 = tt.load %66, %69, %cst_1 : tensor<32x64x!tt.ptr<f16>, #blocked1>
        %71 = ttg.local_alloc %70 : (tensor<32x64xf16, #blocked1>) -> !ttg.memdesc<32x64xf16, #shared1, #smem>
        %72 = ttg.local_load %61 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %73 = ttg.local_load %71 : !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %74 = tt.dot %72, %73, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        scf.yield %74 : tensor<32x64xf32, #mma>
      }
      %41 = tt.expand_dims %26 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %42 = arith.muli %41, %cst_4 : tensor<32x1xi32, #blocked1>
      %43 = tt.addptr %14, %42 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
      %44 = tt.broadcast %43 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
      %45 = tt.addptr %44, %37 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
      %46 = arith.cmpi slt, %41, %cst_6 : tensor<32x1xi32, #blocked1>
      %47 = tt.broadcast %46 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %48 = arith.andi %47, %39 : tensor<32x64xi1, #blocked1>
      %49 = ttg.convert_layout %40 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked1>
      tt.store %45, %49, %48 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    }
    tt.return
  }
}
