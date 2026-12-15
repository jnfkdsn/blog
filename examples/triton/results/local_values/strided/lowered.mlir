module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @affine(%arg0: !llvm.struct<(f32, f32, f32, f32)>, %arg1: !llvm.struct<(f32, f32, f32, f32)>, %arg2: !llvm.struct<(f32, f32, f32, f32)>, %arg3: !llvm.ptr<3>, %arg4: !llvm.ptr<1>, %arg5: !llvm.ptr<1>) -> !llvm.struct<(f32, f32, f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %2 = llvm.extractvalue %arg0[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %3 = llvm.extractvalue %arg0[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %4 = llvm.extractvalue %arg1[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %5 = llvm.extractvalue %arg1[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %6 = llvm.extractvalue %arg1[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %7 = llvm.extractvalue %arg1[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %8 = llvm.fmul %0, %4 : f32
    %9 = llvm.fmul %1, %5 : f32
    %10 = llvm.fmul %2, %6 : f32
    %11 = llvm.fmul %3, %7 : f32
    %12 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
    %13 = llvm.insertvalue %8, %12[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %14 = llvm.insertvalue %9, %13[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %15 = llvm.insertvalue %10, %14[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %16 = llvm.insertvalue %11, %15[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %17 = llvm.extractvalue %16[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %18 = llvm.extractvalue %16[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %19 = llvm.extractvalue %16[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %20 = llvm.extractvalue %16[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %21 = llvm.extractvalue %arg2[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %22 = llvm.extractvalue %arg2[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %23 = llvm.extractvalue %arg2[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %24 = llvm.extractvalue %arg2[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %25 = llvm.fadd %17, %21 : f32
    %26 = llvm.fadd %18, %22 : f32
    %27 = llvm.fadd %19, %23 : f32
    %28 = llvm.fadd %20, %24 : f32
    %29 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
    %30 = llvm.insertvalue %25, %29[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %31 = llvm.insertvalue %26, %30[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %32 = llvm.insertvalue %27, %31[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %33 = llvm.insertvalue %28, %32[3] : !llvm.struct<(f32, f32, f32, f32)> 
    llvm.return %33 : !llvm.struct<(f32, f32, f32, f32)>
  }
}

