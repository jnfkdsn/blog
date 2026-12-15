module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @affine(%arg0: !llvm.struct<(f32, f32, f32, f32)>, %arg1: !llvm.struct<(f32, f32, f32, f32)>, %arg2: !llvm.struct<(f32, f32, f32, f32)>, %arg3: !llvm.ptr<3>, %arg4: !llvm.ptr<1>, %arg5: !llvm.ptr<1>) -> !llvm.struct<(f32, f32, f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
    %1 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %2 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %3 = llvm.extractvalue %arg0[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %4 = llvm.extractvalue %arg0[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %5 = llvm.extractvalue %arg1[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %6 = llvm.extractvalue %arg1[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %7 = llvm.extractvalue %arg1[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %8 = llvm.extractvalue %arg1[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %9 = llvm.fmul %1, %5 : f32
    %10 = llvm.fmul %2, %6 : f32
    %11 = llvm.fmul %3, %7 : f32
    %12 = llvm.fmul %4, %8 : f32
    %13 = llvm.extractvalue %arg2[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %14 = llvm.extractvalue %arg2[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %15 = llvm.extractvalue %arg2[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %16 = llvm.extractvalue %arg2[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %17 = llvm.fadd %9, %13 : f32
    %18 = llvm.fadd %10, %14 : f32
    %19 = llvm.fadd %11, %15 : f32
    %20 = llvm.fadd %12, %16 : f32
    %21 = llvm.insertvalue %17, %0[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %22 = llvm.insertvalue %18, %21[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %23 = llvm.insertvalue %19, %22[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %24 = llvm.insertvalue %20, %23[3] : !llvm.struct<(f32, f32, f32, f32)> 
    llvm.return %24 : !llvm.struct<(f32, f32, f32, f32)>
  }
}

