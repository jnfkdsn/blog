module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @affine(%arg0: !llvm.struct<(f32, f32)>, %arg1: !llvm.struct<(f32, f32)>, %arg2: !llvm.struct<(f32, f32)>, %arg3: !llvm.ptr<3>, %arg4: !llvm.ptr<1>, %arg5: !llvm.ptr<1>) -> !llvm.struct<(f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.mlir.undef : !llvm.struct<(f32, f32)>
    %1 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32)> 
    %2 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32)> 
    %3 = llvm.extractvalue %arg1[0] : !llvm.struct<(f32, f32)> 
    %4 = llvm.extractvalue %arg1[1] : !llvm.struct<(f32, f32)> 
    %5 = llvm.fmul %1, %3 : f32
    %6 = llvm.fmul %2, %4 : f32
    %7 = llvm.extractvalue %arg2[0] : !llvm.struct<(f32, f32)> 
    %8 = llvm.extractvalue %arg2[1] : !llvm.struct<(f32, f32)> 
    %9 = llvm.fadd %5, %7 : f32
    %10 = llvm.fadd %6, %8 : f32
    %11 = llvm.insertvalue %9, %0[0] : !llvm.struct<(f32, f32)> 
    %12 = llvm.insertvalue %10, %11[1] : !llvm.struct<(f32, f32)> 
    llvm.return %12 : !llvm.struct<(f32, f32)>
  }
}

