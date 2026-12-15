module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @convert(%arg0: !llvm.struct<(f32, f32, f32, f32)>, %arg1: !llvm.ptr<3>, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>) -> !llvm.struct<(f32, f32, f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %2 = llvm.extractvalue %arg0[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %3 = llvm.extractvalue %arg0[3] : !llvm.struct<(f32, f32, f32, f32)> 
    %4 = llvm.mlir.undef : !llvm.struct<(f32, f32, f32, f32)>
    %5 = llvm.insertvalue %0, %4[0] : !llvm.struct<(f32, f32, f32, f32)> 
    %6 = llvm.insertvalue %2, %5[1] : !llvm.struct<(f32, f32, f32, f32)> 
    %7 = llvm.insertvalue %1, %6[2] : !llvm.struct<(f32, f32, f32, f32)> 
    %8 = llvm.insertvalue %3, %7[3] : !llvm.struct<(f32, f32, f32, f32)> 
    llvm.return %8 : !llvm.struct<(f32, f32, f32, f32)>
  }
}

