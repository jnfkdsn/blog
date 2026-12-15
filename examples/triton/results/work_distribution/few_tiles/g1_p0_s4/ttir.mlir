module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_1 = arith.constant dense<64> : tensor<1x64xi32>
    %cst_2 = arith.constant dense<4096> : tensor<1x32xi32>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<4096> : tensor<32x1xi32>
    %c1024_i32 = arith.constant 1024 : i32
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %0 = tt.get_program_id y : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    scf.for %arg3 = %1 to %c2_i32 step %2  : i32 {
      %3 = arith.subi %c2_i32, %arg3 : i32
      %4 = arith.minsi %3, %c1_i32 : i32
      %5 = arith.remsi %c0_i32, %4 : i32
      %6 = arith.addi %arg3, %5 : i32
      %7 = arith.divsi %c0_i32, %4 : i32
      %8 = arith.muli %6, %c32_i32 : i32
      %9 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
      %10 = tt.splat %8 : i32 -> tensor<32xi32>
      %11 = arith.addi %10, %9 : tensor<32xi32>
      %12 = arith.muli %7, %c64_i32 : i32
      %13 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
      %14 = tt.splat %12 : i32 -> tensor<64xi32>
      %15 = arith.addi %14, %13 : tensor<64xi32>
      %16 = arith.muli %0, %c1024_i32 : i32
      %17 = arith.addi %0, %c1_i32 : i32
      %18 = arith.muli %17, %c1024_i32 : i32
      %19 = scf.for %arg4 = %16 to %18 step %c32_i32 iter_args(%arg5 = %cst_5) -> (tensor<32x64xf32>)  : i32 {
        %35 = tt.splat %arg4 : i32 -> tensor<32xi32>
        %36 = arith.addi %35, %9 : tensor<32xi32>
        %37 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %38 = arith.muli %37, %cst_4 : tensor<32x1xi32>
        %39 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %40 = tt.addptr %39, %38 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %41 = tt.expand_dims %36 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %42 = tt.broadcast %40 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
        %43 = tt.broadcast %41 : tensor<1x32xi32> -> tensor<32x32xi32>
        %44 = tt.addptr %42, %43 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
        %45 = arith.cmpi slt, %37, %cst_3 : tensor<32x1xi32>
        %46 = arith.cmpi slt, %41, %cst_2 : tensor<1x32xi32>
        %47 = tt.broadcast %45 : tensor<32x1xi1> -> tensor<32x32xi1>
        %48 = tt.broadcast %46 : tensor<1x32xi1> -> tensor<32x32xi1>
        %49 = arith.andi %47, %48 : tensor<32x32xi1>
        %50 = tt.load %44, %49, %cst_0 : tensor<32x32x!tt.ptr<f16>>
        %51 = tt.expand_dims %36 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %52 = arith.muli %51, %cst_3 : tensor<32x1xi32>
        %53 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %54 = tt.addptr %53, %52 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %55 = tt.expand_dims %15 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %56 = tt.broadcast %54 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
        %57 = tt.broadcast %55 : tensor<1x64xi32> -> tensor<32x64xi32>
        %58 = tt.addptr %56, %57 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %59 = arith.cmpi slt, %51, %cst_4 : tensor<32x1xi32>
        %60 = arith.cmpi slt, %55, %cst_1 : tensor<1x64xi32>
        %61 = tt.broadcast %59 : tensor<32x1xi1> -> tensor<32x64xi1>
        %62 = tt.broadcast %60 : tensor<1x64xi1> -> tensor<32x64xi1>
        %63 = arith.andi %61, %62 : tensor<32x64xi1>
        %64 = tt.load %58, %63, %cst : tensor<32x64x!tt.ptr<f16>>
        %65 = tt.dot %50, %64, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
        scf.yield %65 : tensor<32x64xf32>
      }
      %20 = arith.muli %0, %c4096_i32 : i32
      %21 = tt.addptr %arg2, %20 : !tt.ptr<f32>, i32
      %22 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %23 = arith.muli %22, %cst_3 : tensor<32x1xi32>
      %24 = tt.splat %21 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
      %25 = tt.addptr %24, %23 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
      %26 = tt.expand_dims %15 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %27 = tt.broadcast %25 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
      %28 = tt.broadcast %26 : tensor<1x64xi32> -> tensor<32x64xi32>
      %29 = tt.addptr %27, %28 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
      %30 = arith.cmpi slt, %22, %cst_3 : tensor<32x1xi32>
      %31 = arith.cmpi slt, %26, %cst_1 : tensor<1x64xi32>
      %32 = tt.broadcast %30 : tensor<32x1xi1> -> tensor<32x64xi1>
      %33 = tt.broadcast %31 : tensor<1x64xi1> -> tensor<32x64xi1>
      %34 = arith.andi %32, %33 : tensor<32x64xi1>
      tt.store %29, %19, %34 : tensor<32x64x!tt.ptr<f32>>
    }
    tt.return
  }
}
