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
    %c20_i32 = arith.constant 20 : i32
    %c4_i32 = arith.constant 4 : i32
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
      %15 = arith.divsi %arg3, %c20_i32 : i32
      %16 = arith.muli %15, %c4_i32 : i32
      %17 = arith.subi %c5_i32, %16 : i32
      %18 = arith.minsi %17, %c4_i32 : i32
      %19 = arith.remsi %arg3, %c20_i32 : i32
      %20 = arith.remsi %19, %18 : i32
      %21 = arith.addi %16, %20 : i32
      %22 = arith.divsi %19, %18 : i32
      %23 = arith.muli %21, %c32_i32 : i32
      %24 = tt.splat %23 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %25 = tt.splat %23 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %26 = arith.addi %24, %3 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %27 = arith.addi %25, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
      %28 = arith.muli %22, %c64_i32 : i32
      %29 = tt.splat %28 : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %30 = arith.addi %29, %6 : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
      %31 = tt.expand_dims %26 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
      %32 = arith.muli %31, %cst_7 : tensor<32x1xi32, #blocked>
      %33 = tt.addptr %10, %32 : tensor<32x1x!tt.ptr<f16>, #blocked>, tensor<32x1xi32, #blocked>
      %34 = tt.broadcast %33 : tensor<32x1x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked>
      %35 = arith.cmpi slt, %31, %cst_5 : tensor<32x1xi32, #blocked>
      %36 = tt.broadcast %35 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
      %37 = tt.expand_dims %30 {axis = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x64xi32, #blocked1>
      %38 = tt.broadcast %37 : tensor<1x64xi32, #blocked1> -> tensor<32x64xi32, #blocked1>
      %39 = arith.cmpi slt, %37, %cst_3 : tensor<1x64xi32, #blocked1>
      %40 = tt.broadcast %39 : tensor<1x64xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %41 = scf.for %arg4 = %7 to %9 step %c32_i32 iter_args(%arg5 = %cst) -> (tensor<32x64xf32, #mma>)  : i32 {
        %51 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %52 = tt.splat %arg4 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %53 = arith.addi %51, %4 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %54 = arith.addi %52, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %55 = tt.expand_dims %54 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
        %56 = tt.broadcast %55 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
        %57 = tt.addptr %34, %56 : tensor<32x32x!tt.ptr<f16>, #blocked>, tensor<32x32xi32, #blocked>
        %58 = arith.cmpi slt, %55, %cst_0 : tensor<1x32xi32, #blocked>
        %59 = tt.broadcast %58 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
        %60 = arith.andi %36, %59 : tensor<32x32xi1, #blocked>
        %61 = tt.load %57, %60, %cst_2 : tensor<32x32x!tt.ptr<f16>, #blocked>
        %62 = ttg.local_alloc %61 : (tensor<32x32xf16, #blocked>) -> !ttg.memdesc<32x32xf16, #shared, #smem>
        %63 = tt.expand_dims %53 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
        %64 = arith.muli %63, %cst_4 : tensor<32x1xi32, #blocked1>
        %65 = tt.addptr %11, %64 : tensor<32x1x!tt.ptr<f16>, #blocked1>, tensor<32x1xi32, #blocked1>
        %66 = tt.broadcast %65 : tensor<32x1x!tt.ptr<f16>, #blocked1> -> tensor<32x64x!tt.ptr<f16>, #blocked1>
        %67 = tt.addptr %66, %38 : tensor<32x64x!tt.ptr<f16>, #blocked1>, tensor<32x64xi32, #blocked1>
        %68 = arith.cmpi slt, %63, %cst_8 : tensor<32x1xi32, #blocked1>
        %69 = tt.broadcast %68 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
        %70 = arith.andi %69, %40 : tensor<32x64xi1, #blocked1>
        %71 = tt.load %67, %70, %cst_1 : tensor<32x64x!tt.ptr<f16>, #blocked1>
        %72 = ttg.local_alloc %71 : (tensor<32x64xf16, #blocked1>) -> !ttg.memdesc<32x64xf16, #shared1, #smem>
        %73 = ttg.local_load %62 : !ttg.memdesc<32x32xf16, #shared, #smem> -> tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %74 = ttg.local_load %72 : !ttg.memdesc<32x64xf16, #shared1, #smem> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %75 = tt.dot %73, %74, %arg5, inputPrecision = tf32 : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
        scf.yield %75 : tensor<32x64xf32, #mma>
      }
      %42 = tt.expand_dims %27 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
      %43 = arith.muli %42, %cst_4 : tensor<32x1xi32, #blocked1>
      %44 = tt.addptr %14, %43 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
      %45 = tt.broadcast %44 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x64x!tt.ptr<f32>, #blocked1>
      %46 = tt.addptr %45, %38 : tensor<32x64x!tt.ptr<f32>, #blocked1>, tensor<32x64xi32, #blocked1>
      %47 = arith.cmpi slt, %42, %cst_6 : tensor<32x1xi32, #blocked1>
      %48 = tt.broadcast %47 : tensor<32x1xi1, #blocked1> -> tensor<32x64xi1, #blocked1>
      %49 = arith.andi %48, %40 : tensor<32x64xi1, #blocked1>
      %50 = ttg.convert_layout %41 : tensor<32x64xf32, #mma> -> tensor<32x64xf32, #blocked1>
      tt.store %46, %50, %49 : tensor<32x64x!tt.ptr<f32>, #blocked1>
    }
    tt.return
  }
}
