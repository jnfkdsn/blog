module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func internal @convert(%arg0: !llvm.struct<(f32, f32)>, %arg1: !llvm.ptr<3>, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>) -> !llvm.struct<(f32, f32)> attributes {passthrough = ["noinline"], sym_visibility = "private"} {
    %0 = llvm.extractvalue %arg0[0] : !llvm.struct<(f32, f32)> 
    %1 = llvm.extractvalue %arg0[1] : !llvm.struct<(f32, f32)> 
    %2 = nvvm.read.ptx.sreg.tid.x : i32
    %3 = llvm.mlir.constant(31 : i32) : i32
    %4 = llvm.and %2, %3 : i32
    %5 = llvm.mlir.constant(32 : i32) : i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(1 : i32) : i32
    %8 = llvm.and %4, %7 : i32
    %9 = llvm.mlir.constant(0 : i32) : i32
    %10 = llvm.icmp "eq" %8, %9 : i32
    %11 = llvm.select %10, %1, %0 : i1, f32
    %12 = llvm.mlir.constant(1 : i32) : i32
    %13 = llvm.mlir.constant(31 : i32) : i32
    %14 = llvm.bitcast %11 : f32 to i32
    %15 = llvm.mlir.constant(-1 : i32) : i32
    %16 = nvvm.shfl.sync bfly %15, %14, %12, %13 : i32 -> i32
    %17 = llvm.bitcast %16 : i32 to f32
    %18 = llvm.select %10, %0, %17 : i1, f32
    %19 = llvm.select %10, %17, %1 : i1, f32
    %20 = llvm.mlir.undef : !llvm.struct<(f32, f32)>
    %21 = llvm.insertvalue %18, %20[0] : !llvm.struct<(f32, f32)> 
    %22 = llvm.insertvalue %19, %21[1] : !llvm.struct<(f32, f32)> 
    llvm.return %22 : !llvm.struct<(f32, f32)>
  }
}

