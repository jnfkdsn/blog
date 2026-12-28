module attributes {gpu.container_module} {
  gpu.module @two_slots {
    llvm.mlir.global internal @__wg_rows_0() {addr_space = 3 : i32} : !llvm.array<8 x f32>
    llvm.func @rows(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64, %arg4: i64, %arg5: !llvm.ptr, %arg6: !llvm.ptr, %arg7: i64, %arg8: i64, %arg9: i64) attributes {gpu.kernel, gpu.known_block_size = array<i32: 4, 1, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 4, 1, 1>} {
      %0 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %2 = llvm.insertvalue %arg1, %1[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %3 = llvm.insertvalue %arg2, %2[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %4 = llvm.insertvalue %arg3, %3[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %5 = llvm.insertvalue %arg4, %4[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %6 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %7 = llvm.insertvalue %arg5, %6[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %8 = llvm.insertvalue %arg6, %7[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %9 = llvm.insertvalue %arg7, %8[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %10 = llvm.insertvalue %arg8, %9[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %11 = llvm.insertvalue %arg9, %10[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %12 = llvm.mlir.addressof @__wg_rows_0 : !llvm.ptr<3>
      %13 = llvm.getelementptr %12[0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x f32>
      %14 = llvm.mlir.undef : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %15 = llvm.insertvalue %13, %14[0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %16 = llvm.insertvalue %13, %15[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %17 = llvm.mlir.constant(0 : index) : i64
      %18 = llvm.insertvalue %17, %16[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %19 = llvm.mlir.constant(8 : index) : i64
      %20 = llvm.insertvalue %19, %18[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %21 = llvm.mlir.constant(1 : index) : i64
      %22 = llvm.insertvalue %21, %20[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %23 = llvm.mlir.constant(8 : index) : i64
      %24 = llvm.mlir.constant(4 : index) : i64
      %25 = llvm.mlir.constant(1 : index) : i64
      %26 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 4> : i32
      %27 = llvm.sext %26 : i32 to i64
      %28 = llvm.add %27, %24 : i64
      %29 = llvm.add %27, %23 : i64
      %30 = llvm.add %27, %25 : i64
      %31 = llvm.urem %30, %24 : i64
      %32 = llvm.add %31, %24 : i64
      %33 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %34 = llvm.getelementptr %33[%27] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %35 = llvm.extractvalue %5[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %36 = llvm.getelementptr %35[%27] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %37 = llvm.addrspacecast %36 : !llvm.ptr to !llvm.ptr<1>
      nvvm.cp.async.shared.global %34, %37, 4, cache =  ca : !llvm.ptr<3>, !llvm.ptr<1>
      nvvm.cp.async.commit.group
      %38 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %39 = llvm.getelementptr %38[%28] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %40 = llvm.extractvalue %5[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %41 = llvm.getelementptr %40[%28] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %42 = llvm.addrspacecast %41 : !llvm.ptr to !llvm.ptr<1>
      nvvm.cp.async.shared.global %39, %42, 4, cache =  ca : !llvm.ptr<3>, !llvm.ptr<1>
      nvvm.cp.async.commit.group
      nvvm.cp.async.wait.group 1
      nvvm.barrier0
      %43 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %44 = llvm.getelementptr %43[%31] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %45 = llvm.load %44 : !llvm.ptr<3> -> f32
      %46 = llvm.extractvalue %11[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %47 = llvm.getelementptr %46[%27] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %45, %47 : f32, !llvm.ptr
      nvvm.barrier0
      %48 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %49 = llvm.getelementptr %48[%27] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %50 = llvm.extractvalue %5[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %51 = llvm.getelementptr %50[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %52 = llvm.addrspacecast %51 : !llvm.ptr to !llvm.ptr<1>
      nvvm.cp.async.shared.global %49, %52, 4, cache =  ca : !llvm.ptr<3>, !llvm.ptr<1>
      nvvm.cp.async.commit.group
      nvvm.cp.async.wait.group 1
      nvvm.barrier0
      %53 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %54 = llvm.getelementptr %53[%32] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %55 = llvm.load %54 : !llvm.ptr<3> -> f32
      %56 = llvm.extractvalue %11[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %57 = llvm.getelementptr %56[%28] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %55, %57 : f32, !llvm.ptr
      nvvm.cp.async.wait.group 0
      nvvm.barrier0
      %58 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %59 = llvm.getelementptr %58[%31] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %60 = llvm.load %59 : !llvm.ptr<3> -> f32
      %61 = llvm.extractvalue %11[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %62 = llvm.getelementptr %61[%29] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %60, %62 : f32, !llvm.ptr
      llvm.return
    }
  }
}
