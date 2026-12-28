module attributes {gpu.container_module} {
  func.func @exchange(%arg0: memref<?xf32>, %arg1: memref<?xf32>) attributes {llvm.emit_c_interface} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cst = arith.constant 0.000000e+00 : f32
    %dim = memref.dim %arg0, %c0 : memref<?xf32>
    %0 = arith.cmpi ugt, %dim, %c0 : index
    cf.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %cast = memref.cast %arg0 : memref<?xf32> to memref<*xf32>
    %cast_0 = memref.cast %arg1 : memref<?xf32> to memref<*xf32>
    gpu.host_register %cast : memref<*xf32>
    gpu.host_register %cast_0 : memref<*xf32>
    %1 = arith.ceildivui %dim, %c4 : index
    %2 = gpu.wait async
    %memref, %asyncToken = gpu.alloc async [%2] (%dim) : memref<?xf32>
    %memref_1, %asyncToken_2 = gpu.alloc async [%asyncToken] (%dim) : memref<?xf32>
    %3 = gpu.memcpy async [%asyncToken_2] %memref, %arg0 : memref<?xf32>, memref<?xf32>
    %4 = gpu.launch_func async [%3] @exchange_kernel::@exchange_kernel blocks in (%1, %c1, %c1) threads in (%c4, %c1, %c1)  args(%dim : index, %memref : memref<?xf32>, %cst : f32, %c1 : index, %c4 : index, %memref_1 : memref<?xf32>)
    %5 = gpu.memcpy async [%4] %arg1, %memref_1 : memref<?xf32>, memref<?xf32>
    %6 = gpu.dealloc async [%5] %memref : memref<?xf32>
    %7 = gpu.dealloc async [%6] %memref_1 : memref<?xf32>
    gpu.wait [%7]
    gpu.host_unregister %cast : memref<*xf32>
    gpu.host_unregister %cast_0 : memref<*xf32>
    cf.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    return
  }
  gpu.module @exchange_kernel {
    llvm.mlir.global internal @__wg_exchange_kernel_0() {addr_space = 3 : i32} : !llvm.array<4 x f32>
    llvm.func @exchange_kernel(%arg0: i64, %arg1: !llvm.ptr, %arg2: !llvm.ptr, %arg3: i64, %arg4: i64, %arg5: i64, %arg6: f32, %arg7: i64, %arg8: i64, %arg9: !llvm.ptr, %arg10: !llvm.ptr, %arg11: i64, %arg12: i64, %arg13: i64) attributes {gpu.kernel, gpu.known_block_size = array<i32: 4, 1, 1>, nvvm.kernel, nvvm.maxntid = array<i32: 4, 1, 1>} {
      %0 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %1 = llvm.insertvalue %arg9, %0[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %2 = llvm.insertvalue %arg10, %1[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %3 = llvm.insertvalue %arg11, %2[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %4 = llvm.insertvalue %arg12, %3[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %5 = llvm.insertvalue %arg13, %4[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %6 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %7 = llvm.insertvalue %arg1, %6[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %8 = llvm.insertvalue %arg2, %7[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %9 = llvm.insertvalue %arg3, %8[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %10 = llvm.insertvalue %arg4, %9[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %11 = llvm.insertvalue %arg5, %10[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %12 = llvm.mlir.addressof @__wg_exchange_kernel_0 : !llvm.ptr<3>
      %13 = llvm.getelementptr %12[0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<4 x f32>
      %14 = llvm.mlir.undef : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %15 = llvm.insertvalue %13, %14[0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %16 = llvm.insertvalue %13, %15[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %17 = llvm.mlir.constant(0 : index) : i64
      %18 = llvm.insertvalue %17, %16[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %19 = llvm.mlir.constant(4 : index) : i64
      %20 = llvm.insertvalue %19, %18[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %21 = llvm.mlir.constant(1 : index) : i64
      %22 = llvm.insertvalue %21, %20[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %23 = nvvm.read.ptx.sreg.ctaid.x : i32
      %24 = llvm.sext %23 : i32 to i64
      %25 = nvvm.read.ptx.sreg.tid.x range <i32, 0, 4> : i32
      %26 = llvm.sext %25 : i32 to i64
      %27 = nvvm.read.ptx.sreg.ntid.x range <i32, 1, 5> : i32
      %28 = llvm.sext %27 : i32 to i64
      %29 = llvm.mul %24, %28 : i64
      %30 = llvm.add %29, %26 : i64
      %31 = llvm.icmp "ult" %30, %arg0 : i64
      llvm.cond_br %31, ^bb1, ^bb2
    ^bb1:  // pred: ^bb0
      %32 = llvm.extractvalue %11[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %33 = llvm.getelementptr %32[%30] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      %34 = llvm.load %33 : !llvm.ptr -> f32
      llvm.br ^bb3(%34 : f32)
    ^bb2:  // pred: ^bb0
      llvm.br ^bb3(%arg6 : f32)
    ^bb3(%35: f32):  // 2 preds: ^bb1, ^bb2
      llvm.br ^bb4
    ^bb4:  // pred: ^bb3
      %36 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %37 = llvm.getelementptr %36[%26] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      llvm.store %35, %37 : f32, !llvm.ptr<3>
      nvvm.barrier0
      llvm.cond_br %31, ^bb5, ^bb6
    ^bb5:  // pred: ^bb4
      %38 = llvm.add %26, %arg7 : i64
      %39 = llvm.urem %38, %arg8 : i64
      %40 = llvm.extractvalue %22[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<1 x i64>, array<1 x i64>)>
      %41 = llvm.getelementptr %40[%39] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
      %42 = llvm.load %41 : !llvm.ptr<3> -> f32
      %43 = llvm.extractvalue %5[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
      %44 = llvm.getelementptr %43[%30] : (!llvm.ptr, i64) -> !llvm.ptr, f32
      llvm.store %42, %44 : f32, !llvm.ptr
      llvm.br ^bb6
    ^bb6:  // 2 preds: ^bb4, ^bb5
      llvm.return
    }
  }
}
