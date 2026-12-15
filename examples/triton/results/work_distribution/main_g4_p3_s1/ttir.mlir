module {
  tt.func public @matmul(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c20_i32 = arith.constant 20 : i32
    %c4_i32 = arith.constant 4 : i32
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
      %3 = arith.divsi %arg3, %c20_i32 : i32
      %4 = arith.muli %3, %c4_i32 : i32
      %5 = arith.subi %c5_i32, %4 : i32
      %6 = arith.minsi %5, %c4_i32 : i32
      %7 = arith.remsi %arg3, %c20_i32 : i32
      %8 = arith.remsi %7, %6 : i32
      %9 = arith.addi %4, %8 : i32
      %10 = arith.divsi %7, %6 : i32
      %11 = arith.muli %9, %c32_i32 : i32
      %12 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
      %13 = tt.splat %11 : i32 -> tensor<32xi32>
      %14 = arith.addi %13, %12 : tensor<32xi32>
      %15 = arith.muli %10, %c64_i32 : i32
      %16 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
      %17 = tt.splat %15 : i32 -> tensor<64xi32>
      %18 = arith.addi %17, %16 : tensor<64xi32>
      %19 = arith.muli %0, %c96_i32 : i32
      %20 = arith.addi %0, %c1_i32 : i32
      %21 = arith.muli %20, %c96_i32 : i32
      %22 = scf.for %arg4 = %19 to %21 step %c32_i32 iter_args(%arg5 = %cst_6) -> (tensor<32x64xf32>)  : i32 {
        %38 = tt.splat %arg4 : i32 -> tensor<32xi32>
        %39 = arith.addi %38, %12 : tensor<32xi32>
        %40 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %41 = arith.muli %40, %cst_5 : tensor<32x1xi32>
        %42 = tt.splat %arg0 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %43 = tt.addptr %42, %41 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %44 = tt.expand_dims %39 {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %45 = tt.broadcast %43 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
        %46 = tt.broadcast %44 : tensor<1x32xi32> -> tensor<32x32xi32>
        %47 = tt.addptr %45, %46 : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
        %48 = arith.cmpi slt, %40, %cst_4 : tensor<32x1xi32>
        %49 = arith.cmpi slt, %44, %cst_3 : tensor<1x32xi32>
        %50 = tt.broadcast %48 : tensor<32x1xi1> -> tensor<32x32xi1>
        %51 = tt.broadcast %49 : tensor<1x32xi1> -> tensor<32x32xi1>
        %52 = arith.andi %50, %51 : tensor<32x32xi1>
        %53 = tt.load %47, %52, %cst_0 : tensor<32x32x!tt.ptr<f16>>
        %54 = tt.expand_dims %39 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %55 = arith.muli %54, %cst_2 : tensor<32x1xi32>
        %56 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
        %57 = tt.addptr %56, %55 : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
        %58 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %59 = tt.broadcast %57 : tensor<32x1x!tt.ptr<f16>> -> tensor<32x64x!tt.ptr<f16>>
        %60 = tt.broadcast %58 : tensor<1x64xi32> -> tensor<32x64xi32>
        %61 = tt.addptr %59, %60 : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %62 = arith.cmpi slt, %54, %cst_5 : tensor<32x1xi32>
        %63 = arith.cmpi slt, %58, %cst_1 : tensor<1x64xi32>
        %64 = tt.broadcast %62 : tensor<32x1xi1> -> tensor<32x64xi1>
        %65 = tt.broadcast %63 : tensor<1x64xi1> -> tensor<32x64xi1>
        %66 = arith.andi %64, %65 : tensor<32x64xi1>
        %67 = tt.load %61, %66, %cst : tensor<32x64x!tt.ptr<f16>>
        %68 = tt.dot %53, %67, %arg5, inputPrecision = tf32 : tensor<32x32xf16> * tensor<32x64xf16> -> tensor<32x64xf32>
        scf.yield %68 : tensor<32x64xf32>
      }
      %23 = arith.muli %0, %c33153_i32 : i32
      %24 = tt.addptr %arg2, %23 : !tt.ptr<f32>, i32
      %25 = tt.expand_dims %14 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
      %26 = arith.muli %25, %cst_2 : tensor<32x1xi32>
      %27 = tt.splat %24 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
      %28 = tt.addptr %27, %26 : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
      %29 = tt.expand_dims %18 {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
      %30 = tt.broadcast %28 : tensor<32x1x!tt.ptr<f32>> -> tensor<32x64x!tt.ptr<f32>>
      %31 = tt.broadcast %29 : tensor<1x64xi32> -> tensor<32x64xi32>
      %32 = tt.addptr %30, %31 : tensor<32x64x!tt.ptr<f32>>, tensor<32x64xi32>
      %33 = arith.cmpi slt, %25, %cst_4 : tensor<32x1xi32>
      %34 = arith.cmpi slt, %29, %cst_1 : tensor<1x64xi32>
      %35 = tt.broadcast %33 : tensor<32x1xi1> -> tensor<32x64xi1>
      %36 = tt.broadcast %34 : tensor<1x64xi1> -> tensor<32x64xi1>
      %37 = arith.andi %35, %36 : tensor<32x64xi1>
      tt.store %32, %22, %37 : tensor<32x64x!tt.ptr<f32>>
    }
    tt.return
  }
}
