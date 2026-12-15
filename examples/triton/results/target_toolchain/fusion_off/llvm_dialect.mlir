module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 0 : i32, ttg.target = "cuda:89", ttg.tensor_memory_size = 0 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.total-num-warps" = 4 : i32, "ttng.two-ctas" = false} {
  llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
  llvm.func @affine(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32, tt.pointee_type = f32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32, tt.pointee_type = f32}, %arg2: f32, %arg3: f32, %arg4: i32, %arg5: !llvm.ptr<1>, %arg6: !llvm.ptr<1>) attributes {noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 128>} {
    %0 = llvm.mlir.undef : vector<1xf32>
    %1 = llvm.mlir.constant(1 : i32) : i32
    %2 = llvm.mlir.constant(5 : i32) : i32
    %3 = llvm.mlir.constant(0 : i32) : i32
    %4 = llvm.mlir.constant(32 : i32) : i32
    %5 = llvm.mlir.constant(127 : i32) : i32
    %6 = llvm.mlir.constant(0 : index) : i32
    %7 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %8 = llvm.mlir.constant(256 : i32) : i32
    %9 = nvvm.read.ptx.sreg.ctaid.x : i32
    %10 = llvm.mul %9, %8 : i32
    %11 = nvvm.read.ptx.sreg.tid.x : i32
    %12 = llvm.and %11, %5 : i32
    %13 = llvm.urem %12, %4 : i32
    %14 = llvm.udiv %11, %4 : i32
    %15 = llvm.shl %13, %3 : i32
    %16 = llvm.or %3, %15 : i32
    %17 = llvm.shl %14, %2 : i32
    %18 = llvm.or %16, %17 : i32
    %19 = llvm.and %18, %5 : i32
    %20 = llvm.shl %19, %1 : i32
    %21 = llvm.or disjoint %20, %3 : i32
    %22 = llvm.xor %3, %21 : i32
    %23 = llvm.xor %22, %3 : i32
    %24 = llvm.xor %22, %1 : i32
    %25 = llvm.add %23, %6 : i32
    %26 = llvm.add %24, %6 : i32
    %27 = llvm.add %10, %25 : i32
    %28 = llvm.add %10, %26 : i32
    %29 = llvm.getelementptr %arg0[%27] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %30 = llvm.getelementptr %arg0[%28] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %31 = llvm.icmp "slt" %27, %arg4 : i32
    %32 = llvm.icmp "slt" %28, %arg4 : i32
    %33 = llvm.insertelement %7, %0[%6 : i32] : vector<1xf32>
    %34 = llvm.bitcast %33 : vector<1xf32> to i32
    %35 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b" %34, %29, %31 : (i32, !llvm.ptr<1>, i1) -> i32
    %36 = llvm.bitcast %35 : i32 to vector<1xf32>
    %37 = llvm.extractelement %36[%6 : i32] : vector<1xf32>
    %38 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b" %34, %30, %32 : (i32, !llvm.ptr<1>, i1) -> i32
    %39 = llvm.bitcast %38 : i32 to vector<1xf32>
    %40 = llvm.extractelement %39[%6 : i32] : vector<1xf32>
    %41 = llvm.fmul %37, %arg2 : f32
    %42 = llvm.fmul %40, %arg2 : f32
    %43 = llvm.fadd %41, %arg3 : f32
    %44 = llvm.fadd %42, %arg3 : f32
    %45 = llvm.getelementptr %arg1[%27] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %46 = llvm.getelementptr %arg1[%28] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    %47 = llvm.insertelement %43, %0[%3 : i32] : vector<1xf32>
    %48 = llvm.bitcast %47 : vector<1xf32> to i32
    %49 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b" %48, %45, %31 : (i32, !llvm.ptr<1>, i1) -> !llvm.void
    %50 = llvm.insertelement %44, %0[%3 : i32] : vector<1xf32>
    %51 = llvm.bitcast %50 : vector<1xf32> to i32
    %52 = llvm.inline_asm has_side_effects asm_dialect = att operand_attrs = [] "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b" %51, %46, %32 : (i32, !llvm.ptr<1>, i1) -> !llvm.void
    llvm.return
  }
}
