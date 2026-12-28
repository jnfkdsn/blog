; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @elementwise(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, ptr nocapture readnone %5, ptr nocapture writeonly %6, i64 %7, i64 %8, i64 %9) local_unnamed_addr #0 {
  %11 = icmp sgt i64 %3, 0
  br i1 %11, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %10, %.lr.ph
  %12 = phi i64 [ %24, %.lr.ph ], [ 0, %10 ]
  %13 = sub i64 %3, %12
  %14 = tail call i64 @llvm.smin.i64(i64 %13, i64 4)
  %15 = trunc i64 %14 to i32
  %16 = insertelement <4 x i32> poison, i32 %15, i64 0
  %17 = shufflevector <4 x i32> %16, <4 x i32> poison, <4 x i32> zeroinitializer
  %18 = icmp sgt <4 x i32> %17, <i32 0, i32 1, i32 2, i32 3>
  %19 = getelementptr float, ptr %1, i64 %12
  %20 = tail call <4 x float> @llvm.masked.load.v4f32.p0(ptr %19, i32 4, <4 x i1> %18, <4 x float> zeroinitializer)
  %21 = fadd <4 x float> %20, splat (float 1.000000e+00)
  %22 = fmul <4 x float> %21, splat (float 2.000000e+00)
  %23 = getelementptr float, ptr %6, i64 %12
  tail call void @llvm.masked.store.v4f32.p0(<4 x float> %22, ptr %23, i32 4, <4 x i1> %18)
  %24 = add i64 %12, 4
  %25 = icmp slt i64 %24, %3
  br i1 %25, label %.lr.ph, label %._crit_edge

._crit_edge:                                      ; preds = %.lr.ph, %10
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_elementwise(ptr nocapture readonly %0, ptr nocapture readonly %1) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.elt12 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack13 = load ptr, ptr %.elt12, align 8
  %3 = icmp sgt i64 %.unpack6.unpack, 0
  br i1 %3, label %.lr.ph.i, label %elementwise.exit

.lr.ph.i:                                         ; preds = %2, %.lr.ph.i
  %4 = phi i64 [ %16, %.lr.ph.i ], [ 0, %2 ]
  %5 = sub i64 %.unpack6.unpack, %4
  %6 = tail call i64 @llvm.smin.i64(i64 %5, i64 4)
  %7 = trunc i64 %6 to i32
  %8 = insertelement <4 x i32> poison, i32 %7, i64 0
  %9 = shufflevector <4 x i32> %8, <4 x i32> poison, <4 x i32> zeroinitializer
  %10 = icmp sgt <4 x i32> %9, <i32 0, i32 1, i32 2, i32 3>
  %11 = getelementptr float, ptr %.unpack2, i64 %4
  %12 = tail call <4 x float> @llvm.masked.load.v4f32.p0(ptr readonly %11, i32 4, <4 x i1> %10, <4 x float> zeroinitializer)
  %13 = fadd <4 x float> %12, splat (float 1.000000e+00)
  %14 = fmul <4 x float> %13, splat (float 2.000000e+00)
  %15 = getelementptr float, ptr %.unpack13, i64 %4
  tail call void @llvm.masked.store.v4f32.p0(<4 x float> %14, ptr %15, i32 4, <4 x i1> %10)
  %16 = add i64 %4, 4
  %17 = icmp slt i64 %16, %.unpack6.unpack
  br i1 %17, label %.lr.ph.i, label %elementwise.exit

elementwise.exit:                                 ; preds = %.lr.ph.i, %2
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: read)
declare <4 x float> @llvm.masked.load.v4f32.p0(ptr nocapture, i32 immarg, <4 x i1>, <4 x float>) #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: write)
declare void @llvm.masked.store.v4f32.p0(<4 x float>, ptr nocapture, i32 immarg, <4 x i1>) #4

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #1 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) "target-cpu"="x86-64" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: read) "target-cpu"="x86-64" }
attributes #4 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: write) "target-cpu"="x86-64" }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
