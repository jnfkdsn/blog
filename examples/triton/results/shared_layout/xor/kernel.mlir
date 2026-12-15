#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 32, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_copy(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32, %arg3: i32) attributes {noinline = false} {
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %3 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = arith.addi %3, %2 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.get_program_id y : i32
    %6 = arith.muli %5, %c32_i32 : i32
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.splat %6 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %9 = arith.addi %8, %7 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %10 = tt.expand_dims %4 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<32x1xi32, #blocked>
    %11 = tt.splat %arg3 : i32 -> tensor<32x1xi32, #blocked>
    %12 = arith.muli %10, %11 : tensor<32x1xi32, #blocked>
    %13 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked>
    %14 = tt.addptr %13, %12 : tensor<32x1x!tt.ptr<f32>, #blocked>, tensor<32x1xi32, #blocked>
    %15 = tt.expand_dims %9 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x32xi32, #blocked>
    %16 = tt.broadcast %14 : tensor<32x1x!tt.ptr<f32>, #blocked> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    %17 = tt.broadcast %15 : tensor<1x32xi32, #blocked> -> tensor<32x32xi32, #blocked>
    %18 = tt.addptr %16, %17 : tensor<32x32x!tt.ptr<f32>, #blocked>, tensor<32x32xi32, #blocked>
    %19 = tt.splat %arg2 : i32 -> tensor<32x1xi32, #blocked>
    %20 = arith.cmpi slt, %10, %19 : tensor<32x1xi32, #blocked>
    %21 = tt.splat %arg3 : i32 -> tensor<1x32xi32, #blocked>
    %22 = arith.cmpi slt, %15, %21 : tensor<1x32xi32, #blocked>
    %23 = tt.broadcast %20 : tensor<32x1xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %24 = tt.broadcast %22 : tensor<1x32xi1, #blocked> -> tensor<32x32xi1, #blocked>
    %25 = arith.andi %23, %24 : tensor<32x32xi1, #blocked>
    %26 = tt.load %18, %25, %cst : tensor<32x32x!tt.ptr<f32>, #blocked>
    %27 = ttg.local_alloc %26 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %28 = ttg.local_load %27 : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked1>
    %29 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %30 = tt.splat %1 : i32 -> tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %31 = arith.addi %30, %29 : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
    %32 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %33 = tt.splat %6 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %34 = arith.addi %33, %32 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
    %35 = tt.expand_dims %31 {axis = 1 : i32} : tensor<32xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<32x1xi32, #blocked1>
    %36 = tt.splat %arg3 : i32 -> tensor<32x1xi32, #blocked1>
    %37 = arith.muli %35, %36 : tensor<32x1xi32, #blocked1>
    %38 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked1>
    %39 = tt.addptr %38, %37 : tensor<32x1x!tt.ptr<f32>, #blocked1>, tensor<32x1xi32, #blocked1>
    %40 = tt.expand_dims %34 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x32xi32, #blocked1>
    %41 = tt.broadcast %39 : tensor<32x1x!tt.ptr<f32>, #blocked1> -> tensor<32x32x!tt.ptr<f32>, #blocked1>
    %42 = tt.broadcast %40 : tensor<1x32xi32, #blocked1> -> tensor<32x32xi32, #blocked1>
    %43 = tt.addptr %41, %42 : tensor<32x32x!tt.ptr<f32>, #blocked1>, tensor<32x32xi32, #blocked1>
    %44 = tt.splat %arg2 : i32 -> tensor<32x1xi32, #blocked1>
    %45 = arith.cmpi slt, %35, %44 : tensor<32x1xi32, #blocked1>
    %46 = tt.splat %arg3 : i32 -> tensor<1x32xi32, #blocked1>
    %47 = arith.cmpi slt, %40, %46 : tensor<1x32xi32, #blocked1>
    %48 = tt.broadcast %45 : tensor<32x1xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %49 = tt.broadcast %47 : tensor<1x32xi1, #blocked1> -> tensor<32x32xi1, #blocked1>
    %50 = arith.andi %48, %49 : tensor<32x32xi1, #blocked1>
    tt.store %43, %28, %50 : tensor<32x32x!tt.ptr<f32>, #blocked1>
    tt.return
  }
}

