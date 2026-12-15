module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @affine(%arg0: !llvm.struct<(f32, f32)>, %arg1: !llvm.struct<(f32, f32)>, %arg2: !llvm.struct<(f32, f32)>, %arg3: !llvm.ptr<3>, %arg4: !llvm.ptr<1>, %arg5: !llvm.ptr<1>) -> !llvm.struct<(f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32)> 
    %1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32)> 
    %2 = llvm.extractvalue %arg1[0] : !llvm.struct<(f32, f32)> 
    %3 = llvm.extractvalue %arg1[1] : !llvm.struct<(f32, f32)> 
    %4 = llvm.fmul %0, %2 : f32
    %5 = llvm.fmul %1, %3 : f32
    %6 = llvm.mlir.undef : !llvm.struct<(f32, f32)>
    %7 = llvm.insertvalue %4, %6[0] : !llvm.struct<(f32, f32)> 
    %8 = llvm.insertvalue %5, %7[1] : !llvm.struct<(f32, f32)> 
    %9 = llvm.extractvalue %8[0] : !llvm.struct<(f32, f32)> 
    %10 = llvm.extractvalue %8[1] : !llvm.struct<(f32, f32)> 
    %11 = llvm.extractvalue %arg2[0] : !llvm.struct<(f32, f32)> 
    %12 = llvm.extractvalue %arg2[1] : !llvm.struct<(f32, f32)> 
    %13 = llvm.fadd %9, %11 : f32
    %14 = llvm.fadd %10, %12 : f32
    %15 = llvm.mlir.undef : !llvm.struct<(f32, f32)>
    %16 = llvm.insertvalue %13, %15[0] : !llvm.struct<(f32, f32)> 
    %17 = llvm.insertvalue %14, %16[1] : !llvm.struct<(f32, f32)> 
    llvm.return %17 : !llvm.struct<(f32, f32)>
  }
}

