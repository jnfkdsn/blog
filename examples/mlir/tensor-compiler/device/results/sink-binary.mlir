module attributes {gpu.container_module} {
  llvm.func @exchange(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64, %arg3: i64, %arg4: i64, %arg5: !llvm.ptr, %arg6: !llvm.ptr, %arg7: i64, %arg8: i64, %arg9: i64) attributes {llvm.emit_c_interface} {
    %0 = llvm.mlir.constant(0 : i8) : i8
    %1 = llvm.mlir.zero : !llvm.ptr
    %2 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %3 = llvm.mlir.constant(0 : index) : i64
    %4 = llvm.mlir.constant(1 : index) : i64
    %5 = llvm.mlir.constant(4 : index) : i64
    %6 = llvm.insertvalue %arg5, %2[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %7 = llvm.insertvalue %arg6, %6[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %8 = llvm.insertvalue %arg7, %7[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %9 = llvm.insertvalue %arg8, %8[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %10 = llvm.insertvalue %arg9, %9[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %11 = llvm.insertvalue %arg0, %2[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %12 = llvm.insertvalue %arg1, %11[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %13 = llvm.insertvalue %arg2, %12[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %14 = llvm.insertvalue %arg3, %13[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %15 = llvm.insertvalue %arg4, %14[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %16 = llvm.extractvalue %14[3] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %17 = llvm.alloca %4 x !llvm.array<1 x i64> : (i64) -> !llvm.ptr
    llvm.store %16, %17 : !llvm.array<1 x i64>, !llvm.ptr
    %18 = llvm.getelementptr %17[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1 x i64>
    %19 = llvm.load %18 : !llvm.ptr -> i64
    %20 = llvm.icmp "ugt" %19, %3 : i64
    llvm.cond_br %20, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %21 = llvm.alloca %4 x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)> : (i64) -> !llvm.ptr
    llvm.store %15, %21 : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, !llvm.ptr
    %22 = llvm.alloca %4 x !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)> : (i64) -> !llvm.ptr
    llvm.store %10, %22 : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>, !llvm.ptr
    %23 = llvm.getelementptr %1[1] : (!llvm.ptr) -> !llvm.ptr, f32
    %24 = llvm.ptrtoint %23 : !llvm.ptr to i64
    llvm.call @mgpuMemHostRegisterMemRef(%4, %21, %24) : (i64, !llvm.ptr, i64) -> ()
    llvm.call @mgpuMemHostRegisterMemRef(%4, %22, %24) : (i64, !llvm.ptr, i64) -> ()
    %25 = llvm.icmp "eq" %19, %3 : i64
    %26 = llvm.sub %19, %4 : i64
    %27 = llvm.udiv %26, %5 : i64
    %28 = llvm.add %27, %4 : i64
    %29 = llvm.select %25, %3, %28 : i1, i64
    %30 = llvm.call @mgpuStreamCreate() : () -> !llvm.ptr
    %31 = llvm.getelementptr %1[%19] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %32 = llvm.ptrtoint %31 : !llvm.ptr to i64
    %33 = llvm.call @mgpuMemAlloc(%32, %30, %0) : (i64, !llvm.ptr, i8) -> !llvm.ptr
    %34 = llvm.call @mgpuMemAlloc(%32, %30, %0) : (i64, !llvm.ptr, i8) -> !llvm.ptr
    %35 = llvm.mul %arg4, %arg3 : i64
    %36 = llvm.getelementptr %1[%35] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %37 = llvm.ptrtoint %36 : !llvm.ptr to i64
    llvm.call @mgpuMemcpy(%33, %arg1, %37, %30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    gpu.launch_func <%30 : !llvm.ptr> @exchange_kernel::@exchange_kernel blocks in (%29, %4, %4) threads in (%5, %4, %4) : i64 args(%19 : i64, %33 : !llvm.ptr, %33 : !llvm.ptr, %3 : i64, %19 : i64, %4 : i64, %34 : !llvm.ptr, %34 : !llvm.ptr, %3 : i64, %19 : i64, %4 : i64)
    %38 = llvm.mul %19, %4 : i64
    %39 = llvm.getelementptr %1[%38] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %40 = llvm.ptrtoint %39 : !llvm.ptr to i64
    llvm.call @mgpuMemcpy(%arg6, %34, %40, %30) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> ()
    llvm.call @mgpuMemFree(%33, %30) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mgpuMemFree(%34, %30) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @mgpuStreamSynchronize(%30) : (!llvm.ptr) -> ()
    llvm.call @mgpuStreamDestroy(%30) : (!llvm.ptr) -> ()
    llvm.call @mgpuMemHostUnregisterMemRef(%4, %21, %24) : (i64, !llvm.ptr, i64) -> ()
    llvm.call @mgpuMemHostUnregisterMemRef(%4, %22, %24) : (i64, !llvm.ptr, i64) -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @_mlir_ciface_exchange(%arg0: !llvm.ptr, %arg1: !llvm.ptr) attributes {llvm.emit_c_interface} {
    %0 = llvm.load %arg0 : !llvm.ptr -> !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %1 = llvm.extractvalue %0[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %2 = llvm.extractvalue %0[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %3 = llvm.extractvalue %0[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %4 = llvm.extractvalue %0[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %5 = llvm.extractvalue %0[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %6 = llvm.load %arg1 : !llvm.ptr -> !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %7 = llvm.extractvalue %6[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %8 = llvm.extractvalue %6[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %9 = llvm.extractvalue %6[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %10 = llvm.extractvalue %6[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %11 = llvm.extractvalue %6[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    llvm.call @exchange(%1, %2, %3, %4, %5, %7, %8, %9, %10, %11) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> ()
    llvm.return
  }
  gpu.binary @exchange_kernel  [#gpu.object<#nvvm.target<chip = "sm_80", features = "+ptx70">, properties = {O = 2 : i32}, assembly = "//\0A// Generated by LLVM NVPTX Back-End\0A//\0A\0A.version 7.0\0A.target sm_80\0A.address_size 64\0A\0A\09// .globl\09exchange_kernel\0A// __wg_exchange_kernel_0 has been demoted\0A\0A.visible .entry exchange_kernel(\0A\09.param .u64 exchange_kernel_param_0,\0A\09.param .u64 .ptr .align 1 exchange_kernel_param_1,\0A\09.param .u64 .ptr .align 1 exchange_kernel_param_2,\0A\09.param .u64 exchange_kernel_param_3,\0A\09.param .u64 exchange_kernel_param_4,\0A\09.param .u64 exchange_kernel_param_5,\0A\09.param .u64 .ptr .align 1 exchange_kernel_param_6,\0A\09.param .u64 .ptr .align 1 exchange_kernel_param_7,\0A\09.param .u64 exchange_kernel_param_8,\0A\09.param .u64 exchange_kernel_param_9,\0A\09.param .u64 exchange_kernel_param_10\0A)\0A.maxntid 4, 1, 1\0A{\0A\09.reg .pred \09%p<3>;\0A\09.reg .b32 \09%r<4>;\0A\09.reg .f32 \09%f<6>;\0A\09.reg .b64 \09%rd<20>;\0A\09// demoted variable\0A\09.shared .align 4 .b8 __wg_exchange_kernel_0[16];\0A\09ld.param.u64 \09%rd7, [exchange_kernel_param_0];\0A\09ld.param.u64 \09%rd8, [exchange_kernel_param_7];\0A\09cvta.to.global.u64 \09%rd1, %rd8;\0A\09ld.param.u64 \09%rd9, [exchange_kernel_param_2];\0A\09cvta.to.global.u64 \09%rd10, %rd9;\0A\09mov.u32 \09%r1, %ctaid.x;\0A\09mov.u32 \09%r2, %tid.x;\0A\09cvt.u64.u32 \09%rd2, %r2;\0A\09mov.u32 \09%r3, %ntid.x;\0A\09mul.wide.u32 \09%rd11, %r1, %r3;\0A\09add.s64 \09%rd3, %rd11, %rd2;\0A\09setp.ge.u64 \09%p1, %rd3, %rd7;\0A\09shl.b64 \09%rd12, %rd3, 2;\0A\09mov.f32 \09%f5, 0f00000000;\0A\09@%p1 bra \09$L__BB0_2;\0A\09add.s64 \09%rd4, %rd10, %rd12;\0A\09ld.global.f32 \09%f5, [%rd4];\0A$L__BB0_2:\0A\09shl.b64 \09%rd13, %rd2, 2;\0A\09mov.u64 \09%rd14, __wg_exchange_kernel_0;\0A\09add.s64 \09%rd15, %rd14, %rd13;\0A\09st.shared.f32 \09[%rd15], %f5;\0A\09bar.sync \090;\0A\09@%p1 bra \09$L__BB0_4;\0A\09add.s64 \09%rd5, %rd1, %rd12;\0A\09add.s64 \09%rd17, %rd2, 1;\0A\09and.b64  \09%rd18, %rd17, 3;\0A\09shl.b64 \09%rd19, %rd18, 2;\0A\09add.s64 \09%rd6, %rd14, %rd19;\0A\09ld.shared.f32 \09%f4, [%rd6];\0A\09st.global.f32 \09[%rd5], %f4;\0A$L__BB0_4:\0A\09ret;\0A\0A}\0A\00">]
  llvm.func @mgpuMemHostRegisterMemRef(i64, !llvm.ptr, i64)
  llvm.func @mgpuStreamCreate() -> !llvm.ptr
  llvm.func @mgpuMemAlloc(i64, !llvm.ptr, i8) -> !llvm.ptr
  llvm.func @mgpuMemcpy(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr)
  llvm.func @mgpuMemFree(!llvm.ptr, !llvm.ptr)
  llvm.func @mgpuStreamSynchronize(!llvm.ptr)
  llvm.func @mgpuStreamDestroy(!llvm.ptr)
  llvm.func @mgpuMemHostUnregisterMemRef(i64, !llvm.ptr, i64)
}
