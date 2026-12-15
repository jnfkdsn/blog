module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32, "ttng.two-ctas" = false} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @add_one(%arg0: !llvm.ptr<1> {tt.pointee_type = f32}, %arg1: !llvm.ptr<1> {tt.pointee_type = f32}, %arg2: !llvm.ptr<1>, %arg3: !llvm.ptr<1>) attributes {noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 128>} {
    %0 = llvm.mlir.undef : vector<1xf32>
    %1 = llvm.mlir.constant(5 : i32) : i32
    %2 = llvm.mlir.constant(0 : i32) : i32
    %3 = llvm.mlir.constant(32 : i32) : i32
    %4 = llvm.mlir.constant(127 : i32) : i32
    %5 = llvm.mlir.constant(0 : index) : i32
    %6 = llvm.mlir.constant(1.000000e+00 : f32) : f32
    %7 = nvvm.read.ptx.sreg.tid.x : i32
    %8 = llvm.and %7, %4 : i32
    %9 = llvm.urem %8, %3 : i32
    %10 = llvm.udiv %7, %3 : i32
    %11 = llvm.shl %9, %2 : i32
    %12 = llvm.or %2, %11 : i32
    %13 = llvm.shl %10, %1 : i32
    %14 = llvm.or %12, %13 : i32
    %15 = llvm.and %14, %4 : i32
    %16 = llvm.lshr %15, %2 : i32
    %17 = llvm.or disjoint %16, %2 : i32
    %18 = llvm.xor %2, %17 : i32
    %19 = llvm.xor %18, %2 : i32
    %20 = llvm.add %19, %5 : i32
    %21 = llvm.getelementptr %arg1[%20] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %22 = llvm.getelementptr %arg0[%20] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %23 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "mov.u32 $0, 0x0;\0A\09ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l" %22 : (!llvm.ptr<1>) -> i32
    %24 = llvm.bitcast %23 : i32 to vector<1xf32>
    %25 = llvm.extractelement %24[%5 : i32] : vector<1xf32>
    %26 = llvm.fadd %25, %6 : f32
    %27 = llvm.insertelement %26, %0[%2 : i32] : vector<1xf32>
    %28 = llvm.bitcast %27 : vector<1xf32> to i32
    %29 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "st.global.b32 [ $1 + 0 ], { $0 };", "r,l" %28, %21 : (i32, !llvm.ptr<1>) -> !llvm.void
    llvm.return
  }
}

