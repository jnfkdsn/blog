module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %cst_1 = arith.constant dense<64> : tensor<1x64xi32>
    %cst_2 = arith.constant dense<4096> : tensor<1x32xi32>
    %cst_3 = arith.constant dense<64> : tensor<32x1xi32>
    %cst_4 = arith.constant dense<4096> : tensor<32x1xi32>
    %c4096_i32 = arith.constant 4096 : i32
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
      %16 = arith.muli %0, %c4096_i32 : i32
      %17 = arith.addi %0, %c1_i32 : i32
      %18 = arith.muli %17, %c4096_i32 : i32
      %19 = scf.for %arg4 = %16 to %18 step %c32_i32 iter_args(%arg5 = %cst_5) -> (tensor<32x64xf32>)  : i32 {
        %34 = tt.splat %arg4 : i32 -> tensor<32xi32>
        %35 = arith.addi %34, %9 : tensor<32xi32>
        %36 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %37 = arith.muli %36, %cst_4 : tensor<32x1xi32>
        %38 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %39 = tt.addptr %38, %37 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %40 = tt.expand_dims %35 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %41 = tt.broadcast %39 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
        %42 = tt.broadcast %40 : tensor<1x32xi32> -> tensor<32x32xi32>
        %43 = tt.addptr %41, %42 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
        %44 = arith.cmpi slt, %36, %cst_3 : tensor<32x1xi32>
        %45 = arith.cmpi slt, %40, %cst_2 : tensor<1x32xi32>
        %46 = tt.broadcast %44 : tensor<32x1xi1> -> tensor<32x32xi1>
        %47 = tt.broadcast %45 : tensor<1x32xi1> -> tensor<32x32xi1>
        %48 = arith.andi %46, %47 : tensor<32x32xi1>
        %49 = tt.load %43, %48, %cst_0 : tensor<32x32x!tt.ptr<f16>>
        %50 = tt.expand_dims %35 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %51 = arith.muli %50, %cst_3 : tensor<32x1xi32>
        %52 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %53 = tt.addptr %52, %51 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %54 = tt.expand_dims %15 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %55 = tt.broadcast %53 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
        %56 = tt.broadcast %54 : tensor<1x64xi32> -> tensor<32x64xi32>
        %57 = tt.addptr %55, %56 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %58 = arith.cmpi slt, %50, %cst_4 : tensor<32x1xi32>
        %59 = arith.cmpi slt, %54, %cst_1 : tensor<1x64xi32>
        %60 = tt.broadcast %58 : tensor<32x1xi1> -> tensor<32x64xi1>
        %61 = tt.broadcast %59 : tensor<1x64xi1> -> tensor<32x64xi1>
        %62 = arith.andi %60, %61 : tensor<32x64xi1>
        %63 = tt.load %57, %62, %cst : tensor<32x64x!tt.ptr<f16>>
        %64 = tt.dot %49, %63, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
        scf.yield %64 : tensor<32x64xf32>
      }
      %20 = tt.addptr %arg2, %16 : !tt.ptr<f32>, i32
      %21 = tt.expand_dims %11 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %22 = arith.muli %21, %cst_3 : tensor<32x1xi32>
      %23 = tt.splat %20 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
      %24 = tt.addptr %23, %22 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
      %25 = tt.expand_dims %15 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %26 = tt.broadcast %24 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
      %27 = tt.broadcast %25 : tensor<1x64xi32> -> tensor<32x64xi32>
      %28 = tt.addptr %26, %27 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
      %29 = arith.cmpi slt, %21, %cst_3 : tensor<32x1xi32>
      %30 = arith.cmpi slt, %25, %cst_1 : tensor<1x64xi32>
      %31 = tt.broadcast %29 : tensor<32x1xi1> -> tensor<32x64xi1>
      %32 = tt.broadcast %30 : tensor<1x64xi1> -> tensor<32x64xi1>
      %33 = arith.andi %31, %32 : tensor<32x64xi1>
      tt.store %28, %19, %33 : tensor<32x64x!tt.ptr<f32>>
    }
    tt.return
  }
}
