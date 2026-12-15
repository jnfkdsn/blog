module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c33153_i32 = arith.constant 33153 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x64xf16>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<32x32xf16>
    %c25_i32 = arith.constant 25 : i32
    %cst_1 = arith.constant dense<257> : tensor<1x64xi32>
    %cst_2 = arith.constant dense<257> : tensor<32x1xi32>
    %cst_3 = arith.constant dense<65> : tensor<1x32xi32>
    %cst_4 = arith.constant dense<129> : tensor<32x1xi32>
    %cst_5 = arith.constant dense<65> : tensor<32x1xi32>
    %c1_i32 = arith.constant 1 : i32
    %c96_i32 = arith.constant 96 : i32
    %cst_6 = arith.constant dense<0.000000e+00> : tensor<32x64xf32>
    %c64_i32 = arith.constant 64 : i32
    %c32_i32 = arith.constant 32 : i32
    %c5_i32 = arith.constant 5 : i32
    %0 = tt.get_program_id y : i32
    %1 = tt.get_program_id x : i32
    %2 = tt.get_num_programs x : i32
    scf.for %arg3 = %1 to %c25_i32 step %2  : i32 {
      %3 = arith.divsi %arg3, %c5_i32 : i32
      %4 = arith.subi %c5_i32, %3 : i32
      %5 = arith.minsi %4, %c1_i32 : i32
      %6 = arith.remsi %arg3, %c5_i32 : i32
      %7 = arith.remsi %6, %5 : i32
      %8 = arith.addi %3, %7 : i32
      %9 = arith.divsi %6, %5 : i32
      %10 = arith.muli %8, %c32_i32 : i32
      %11 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
      %12 = tt.splat %10 : i32 -> tensor<32xi32>
      %13 = arith.addi %12, %11 : tensor<32xi32>
      %14 = arith.muli %9, %c64_i32 : i32
      %15 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
      %16 = tt.splat %14 : i32 -> tensor<64xi32>
      %17 = arith.addi %16, %15 : tensor<64xi32>
      %18 = arith.muli %0, %c96_i32 : i32
      %19 = arith.addi %0, %c1_i32 : i32
      %20 = arith.muli %19, %c96_i32 : i32
      %21 = scf.for %arg4 = %18 to %20 step %c32_i32 iter_args(%arg5 = %cst_6) -> (tensor<32x64xf32>)  : i32 {
        %37 = tt.splat %arg4 : i32 -> tensor<32xi32>
        %38 = arith.addi %37, %11 : tensor<32xi32>
        %39 = tt.expand_dims %13 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %40 = arith.muli %39, %cst_5 : tensor<32x1xi32>
        %41 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %42 = tt.addptr %41, %40 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %43 = tt.expand_dims %38 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %44 = tt.broadcast %42 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
        %45 = tt.broadcast %43 : tensor<1x32xi32> -> tensor<32x32xi32>
        %46 = tt.addptr %44, %45 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
        %47 = arith.cmpi slt, %39, %cst_4 : tensor<32x1xi32>
        %48 = arith.cmpi slt, %43, %cst_3 : tensor<1x32xi32>
        %49 = tt.broadcast %47 : tensor<32x1xi1> -> tensor<32x32xi1>
        %50 = tt.broadcast %48 : tensor<1x32xi1> -> tensor<32x32xi1>
        %51 = arith.andi %49, %50 : tensor<32x32xi1>
        %52 = tt.load %46, %51, %cst_0 : tensor<32x32x!tt.ptr<f16>>
        %53 = tt.expand_dims %38 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %54 = arith.muli %53, %cst_2 : tensor<32x1xi32>
        %55 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %56 = tt.addptr %55, %54 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %57 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %58 = tt.broadcast %56 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
        %59 = tt.broadcast %57 : tensor<1x64xi32> -> tensor<32x64xi32>
        %60 = tt.addptr %58, %59 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %61 = arith.cmpi slt, %53, %cst_5 : tensor<32x1xi32>
        %62 = arith.cmpi slt, %57, %cst_1 : tensor<1x64xi32>
        %63 = tt.broadcast %61 : tensor<32x1xi1> -> tensor<32x64xi1>
        %64 = tt.broadcast %62 : tensor<1x64xi1> -> tensor<32x64xi1>
        %65 = arith.andi %63, %64 : tensor<32x64xi1>
        %66 = tt.load %60, %65, %cst : tensor<32x64x!tt.ptr<f16>>
        %67 = tt.dot %52, %66, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
        scf.yield %67 : tensor<32x64xf32>
      }
      %22 = arith.muli %0, %c33153_i32 : i32
      %23 = tt.addptr %arg2, %22 : !tt.ptr<f32>, i32
      %24 = tt.expand_dims %13 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %25 = arith.muli %24, %cst_2 : tensor<32x1xi32>
      %26 = tt.splat %23 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
      %27 = tt.addptr %26, %25 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
      %28 = tt.expand_dims %17 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %29 = tt.broadcast %27 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
      %30 = tt.broadcast %28 : tensor<1x64xi32> -> tensor<32x64xi32>
      %31 = tt.addptr %29, %30 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
      %32 = arith.cmpi slt, %24, %cst_4 : tensor<32x1xi32>
      %33 = arith.cmpi slt, %28, %cst_1 : tensor<1x64xi32>
      %34 = tt.broadcast %32 : tensor<32x1xi1> -> tensor<32x64xi1>
      %35 = tt.broadcast %33 : tensor<1x64xi1> -> tensor<32x64xi1>
      %36 = arith.andi %34, %35 : tensor<32x64xi1>
      tt.store %31, %21, %36 : tensor<32x64x!tt.ptr<f32>>
    }
    tt.return
  }
}
