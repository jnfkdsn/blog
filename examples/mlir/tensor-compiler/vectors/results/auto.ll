; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @elementwise(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, ptr nocapture readnone %5, ptr nocapture writeonly %6, i64 %7, i64 %8, i64 %9) local_unnamed_addr #0 {
  %11 = icmp sgt i64 %3, 0
  br i1 %11, label %.lr.ph.preheader, label %._crit_edge

.lr.ph.preheader:                                 ; preds = %10
  %12 = ptrtoint ptr %6 to i64
  %13 = ptrtoint ptr %1 to i64
  %min.iters.check = icmp ult i64 %3, 8
  %14 = sub i64 %12, %13
  %diff.check = icmp ult i64 %14, 32
  %or.cond = select i1 %min.iters.check, i1 true, i1 %diff.check
  br i1 %or.cond, label %.lr.ph.preheader2, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph.preheader
  %n.vec = and i64 %3, 9223372036854775800
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %15 = getelementptr float, ptr %1, i64 %index
  %16 = getelementptr i8, ptr %15, i64 16
  %wide.load = load <4 x float>, ptr %15, align 4
  %wide.load1 = load <4 x float>, ptr %16, align 4
  %17 = fadd <4 x float> %wide.load, splat (float 1.000000e+00)
  %18 = fadd <4 x float> %wide.load1, splat (float 1.000000e+00)
  %19 = fmul <4 x float> %17, splat (float 2.000000e+00)
  %20 = fmul <4 x float> %18, splat (float 2.000000e+00)
  %21 = getelementptr float, ptr %6, i64 %index
  %22 = getelementptr i8, ptr %21, i64 16
  store <4 x float> %19, ptr %21, align 4
  store <4 x float> %20, ptr %22, align 4
  %index.next = add nuw i64 %index, 8
  %23 = icmp eq i64 %index.next, %n.vec
  br i1 %23, label %middle.block, label %vector.body, !llvm.loop !1

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %3, %n.vec
  br i1 %cmp.n, label %._crit_edge, label %.lr.ph.preheader2

.lr.ph.preheader2:                                ; preds = %.lr.ph.preheader, %middle.block
  %.ph = phi i64 [ 0, %.lr.ph.preheader ], [ %n.vec, %middle.block ]
  %xtraiter = and i64 %3, 3
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %.lr.ph.prol.loopexit, label %.lr.ph.prol

.lr.ph.prol:                                      ; preds = %.lr.ph.preheader2, %.lr.ph.prol
  %24 = phi i64 [ %30, %.lr.ph.prol ], [ %.ph, %.lr.ph.preheader2 ]
  %prol.iter = phi i64 [ %prol.iter.next, %.lr.ph.prol ], [ 0, %.lr.ph.preheader2 ]
  %25 = getelementptr float, ptr %1, i64 %24
  %26 = load float, ptr %25, align 4
  %27 = fadd float %26, 1.000000e+00
  %28 = fmul float %27, 2.000000e+00
  %29 = getelementptr float, ptr %6, i64 %24
  store float %28, ptr %29, align 4
  %30 = add nuw nsw i64 %24, 1
  %prol.iter.next = add i64 %prol.iter, 1
  %prol.iter.cmp.not = icmp eq i64 %prol.iter.next, %xtraiter
  br i1 %prol.iter.cmp.not, label %.lr.ph.prol.loopexit, label %.lr.ph.prol, !llvm.loop !4

.lr.ph.prol.loopexit:                             ; preds = %.lr.ph.prol, %.lr.ph.preheader2
  %.unr = phi i64 [ %.ph, %.lr.ph.preheader2 ], [ %30, %.lr.ph.prol ]
  %31 = sub nsw i64 %.ph, %3
  %32 = icmp ugt i64 %31, -4
  br i1 %32, label %._crit_edge, label %.lr.ph

.lr.ph:                                           ; preds = %.lr.ph.prol.loopexit, %.lr.ph
  %33 = phi i64 [ %57, %.lr.ph ], [ %.unr, %.lr.ph.prol.loopexit ]
  %34 = getelementptr float, ptr %1, i64 %33
  %35 = load float, ptr %34, align 4
  %36 = fadd float %35, 1.000000e+00
  %37 = fmul float %36, 2.000000e+00
  %38 = getelementptr float, ptr %6, i64 %33
  store float %37, ptr %38, align 4
  %39 = add nuw nsw i64 %33, 1
  %40 = getelementptr float, ptr %1, i64 %39
  %41 = load float, ptr %40, align 4
  %42 = fadd float %41, 1.000000e+00
  %43 = fmul float %42, 2.000000e+00
  %44 = getelementptr float, ptr %6, i64 %39
  store float %43, ptr %44, align 4
  %45 = add nuw nsw i64 %33, 2
  %46 = getelementptr float, ptr %1, i64 %45
  %47 = load float, ptr %46, align 4
  %48 = fadd float %47, 1.000000e+00
  %49 = fmul float %48, 2.000000e+00
  %50 = getelementptr float, ptr %6, i64 %45
  store float %49, ptr %50, align 4
  %51 = add nuw nsw i64 %33, 3
  %52 = getelementptr float, ptr %1, i64 %51
  %53 = load float, ptr %52, align 4
  %54 = fadd float %53, 1.000000e+00
  %55 = fmul float %54, 2.000000e+00
  %56 = getelementptr float, ptr %6, i64 %51
  store float %55, ptr %56, align 4
  %57 = add nuw nsw i64 %33, 4
  %exitcond.not.3 = icmp eq i64 %57, %3
  br i1 %exitcond.not.3, label %._crit_edge, label %.lr.ph, !llvm.loop !6

._crit_edge:                                      ; preds = %.lr.ph.prol.loopexit, %.lr.ph, %middle.block, %10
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
  br i1 %3, label %.lr.ph.i.preheader, label %elementwise.exit

.lr.ph.i.preheader:                               ; preds = %2
  %.unpack1322 = ptrtoint ptr %.unpack13 to i64
  %.unpack223 = ptrtoint ptr %.unpack2 to i64
  %min.iters.check = icmp ult i64 %.unpack6.unpack, 8
  %4 = sub i64 %.unpack1322, %.unpack223
  %diff.check = icmp ult i64 %4, 32
  %or.cond = select i1 %min.iters.check, i1 true, i1 %diff.check
  br i1 %or.cond, label %.lr.ph.i.preheader25, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph.i.preheader
  %n.vec = and i64 %.unpack6.unpack, 9223372036854775800
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %5 = getelementptr float, ptr %.unpack2, i64 %index
  %6 = getelementptr i8, ptr %5, i64 16
  %wide.load = load <4 x float>, ptr %5, align 4
  %wide.load24 = load <4 x float>, ptr %6, align 4
  %7 = fadd <4 x float> %wide.load, splat (float 1.000000e+00)
  %8 = fadd <4 x float> %wide.load24, splat (float 1.000000e+00)
  %9 = fmul <4 x float> %7, splat (float 2.000000e+00)
  %10 = fmul <4 x float> %8, splat (float 2.000000e+00)
  %11 = getelementptr float, ptr %.unpack13, i64 %index
  %12 = getelementptr i8, ptr %11, i64 16
  store <4 x float> %9, ptr %11, align 4
  store <4 x float> %10, ptr %12, align 4
  %index.next = add nuw i64 %index, 8
  %13 = icmp eq i64 %index.next, %n.vec
  br i1 %13, label %middle.block, label %vector.body, !llvm.loop !7

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %.unpack6.unpack, %n.vec
  br i1 %cmp.n, label %elementwise.exit, label %.lr.ph.i.preheader25

.lr.ph.i.preheader25:                             ; preds = %.lr.ph.i.preheader, %middle.block
  %.ph = phi i64 [ 0, %.lr.ph.i.preheader ], [ %n.vec, %middle.block ]
  %xtraiter = and i64 %.unpack6.unpack, 3
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %.lr.ph.i.prol.loopexit, label %.lr.ph.i.prol

.lr.ph.i.prol:                                    ; preds = %.lr.ph.i.preheader25, %.lr.ph.i.prol
  %14 = phi i64 [ %20, %.lr.ph.i.prol ], [ %.ph, %.lr.ph.i.preheader25 ]
  %prol.iter = phi i64 [ %prol.iter.next, %.lr.ph.i.prol ], [ 0, %.lr.ph.i.preheader25 ]
  %15 = getelementptr float, ptr %.unpack2, i64 %14
  %16 = load float, ptr %15, align 4
  %17 = fadd float %16, 1.000000e+00
  %18 = fmul float %17, 2.000000e+00
  %19 = getelementptr float, ptr %.unpack13, i64 %14
  store float %18, ptr %19, align 4
  %20 = add nuw nsw i64 %14, 1
  %prol.iter.next = add i64 %prol.iter, 1
  %prol.iter.cmp.not = icmp eq i64 %prol.iter.next, %xtraiter
  br i1 %prol.iter.cmp.not, label %.lr.ph.i.prol.loopexit, label %.lr.ph.i.prol, !llvm.loop !8

.lr.ph.i.prol.loopexit:                           ; preds = %.lr.ph.i.prol, %.lr.ph.i.preheader25
  %.unr = phi i64 [ %.ph, %.lr.ph.i.preheader25 ], [ %20, %.lr.ph.i.prol ]
  %21 = sub nsw i64 %.ph, %.unpack6.unpack
  %22 = icmp ugt i64 %21, -4
  br i1 %22, label %elementwise.exit, label %.lr.ph.i

.lr.ph.i:                                         ; preds = %.lr.ph.i.prol.loopexit, %.lr.ph.i
  %23 = phi i64 [ %47, %.lr.ph.i ], [ %.unr, %.lr.ph.i.prol.loopexit ]
  %24 = getelementptr float, ptr %.unpack2, i64 %23
  %25 = load float, ptr %24, align 4
  %26 = fadd float %25, 1.000000e+00
  %27 = fmul float %26, 2.000000e+00
  %28 = getelementptr float, ptr %.unpack13, i64 %23
  store float %27, ptr %28, align 4
  %29 = add nuw nsw i64 %23, 1
  %30 = getelementptr float, ptr %.unpack2, i64 %29
  %31 = load float, ptr %30, align 4
  %32 = fadd float %31, 1.000000e+00
  %33 = fmul float %32, 2.000000e+00
  %34 = getelementptr float, ptr %.unpack13, i64 %29
  store float %33, ptr %34, align 4
  %35 = add nuw nsw i64 %23, 2
  %36 = getelementptr float, ptr %.unpack2, i64 %35
  %37 = load float, ptr %36, align 4
  %38 = fadd float %37, 1.000000e+00
  %39 = fmul float %38, 2.000000e+00
  %40 = getelementptr float, ptr %.unpack13, i64 %35
  store float %39, ptr %40, align 4
  %41 = add nuw nsw i64 %23, 3
  %42 = getelementptr float, ptr %.unpack2, i64 %41
  %43 = load float, ptr %42, align 4
  %44 = fadd float %43, 1.000000e+00
  %45 = fmul float %44, 2.000000e+00
  %46 = getelementptr float, ptr %.unpack13, i64 %41
  store float %45, ptr %46, align 4
  %47 = add nuw nsw i64 %23, 4
  %exitcond.not.i.3 = icmp eq i64 %47, %.unpack6.unpack
  br i1 %exitcond.not.i.3, label %elementwise.exit, label %.lr.ph.i, !llvm.loop !9

elementwise.exit:                                 ; preds = %.lr.ph.i.prol.loopexit, %.lr.ph.i, %middle.block, %2
  ret void
}

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #1 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2, !3}
!2 = !{!"llvm.loop.isvectorized", i32 1}
!3 = !{!"llvm.loop.unroll.runtime.disable"}
!4 = distinct !{!4, !5}
!5 = !{!"llvm.loop.unroll.disable"}
!6 = distinct !{!6, !2}
!7 = distinct !{!7, !2, !3}
!8 = distinct !{!8, !5}
!9 = distinct !{!9, !2}
