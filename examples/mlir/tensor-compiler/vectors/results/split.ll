; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @elementwise(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, ptr nocapture readnone %5, ptr nocapture writeonly %6, i64 %7, i64 %8, i64 %9) local_unnamed_addr #0 {
  %11 = ptrtoint ptr %1 to i64
  %12 = ptrtoint ptr %6 to i64
  %13 = and i64 %3, -4
  %14 = icmp sgt i64 %3, 3
  br i1 %14, label %.lr.ph.preheader, label %.preheader

.lr.ph.preheader:                                 ; preds = %10
  %15 = add nsw i64 %13, -1
  %16 = lshr i64 %15, 2
  %17 = add nuw nsw i64 %16, 1
  %xtraiter = and i64 %17, 3
  %18 = icmp ult i64 %15, 12
  br i1 %18, label %.preheader.loopexit.unr-lcssa, label %.lr.ph.preheader.new

.lr.ph.preheader.new:                             ; preds = %.lr.ph.preheader
  %unroll_iter = and i64 %17, 9223372036854775804
  br label %.lr.ph

.preheader.loopexit.unr-lcssa:                    ; preds = %.lr.ph, %.lr.ph.preheader
  %.unr = phi i64 [ 0, %.lr.ph.preheader ], [ %63, %.lr.ph ]
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %.preheader, label %.lr.ph.epil

.lr.ph.epil:                                      ; preds = %.preheader.loopexit.unr-lcssa, %.lr.ph.epil
  %19 = phi i64 [ %25, %.lr.ph.epil ], [ %.unr, %.preheader.loopexit.unr-lcssa ]
  %epil.iter = phi i64 [ %epil.iter.next, %.lr.ph.epil ], [ 0, %.preheader.loopexit.unr-lcssa ]
  %20 = getelementptr float, ptr %1, i64 %19
  %21 = load <4 x float>, ptr %20, align 4
  %22 = fadd <4 x float> %21, splat (float 1.000000e+00)
  %23 = fmul <4 x float> %22, splat (float 2.000000e+00)
  %24 = getelementptr float, ptr %6, i64 %19
  store <4 x float> %23, ptr %24, align 4
  %25 = add nuw nsw i64 %19, 4
  %epil.iter.next = add i64 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i64 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %.preheader, label %.lr.ph.epil, !llvm.loop !1

.preheader:                                       ; preds = %.preheader.loopexit.unr-lcssa, %.lr.ph.epil, %10
  %.not = icmp eq i64 %13, %3
  br i1 %.not, label %._crit_edge, label %.lr.ph3.preheader

.lr.ph3.preheader:                                ; preds = %.preheader
  %26 = or disjoint i64 %13, 1
  %smax = tail call i64 @llvm.smax.i64(i64 %3, i64 %26)
  %27 = sub i64 %smax, %13
  %min.iters.check = icmp ult i64 %27, 8
  %28 = sub i64 %12, %11
  %diff.check = icmp ult i64 %28, 32
  %or.cond = select i1 %min.iters.check, i1 true, i1 %diff.check
  br i1 %or.cond, label %.lr.ph3.preheader5, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph3.preheader
  %n.vec = and i64 %27, -8
  %29 = add i64 %13, %n.vec
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %offset.idx = add i64 %13, %index
  %30 = getelementptr float, ptr %1, i64 %offset.idx
  %31 = getelementptr i8, ptr %30, i64 16
  %wide.load = load <4 x float>, ptr %30, align 4
  %wide.load4 = load <4 x float>, ptr %31, align 4
  %32 = fadd <4 x float> %wide.load, splat (float 1.000000e+00)
  %33 = fadd <4 x float> %wide.load4, splat (float 1.000000e+00)
  %34 = fmul <4 x float> %32, splat (float 2.000000e+00)
  %35 = fmul <4 x float> %33, splat (float 2.000000e+00)
  %36 = getelementptr float, ptr %6, i64 %offset.idx
  %37 = getelementptr i8, ptr %36, i64 16
  store <4 x float> %34, ptr %36, align 4
  store <4 x float> %35, ptr %37, align 4
  %index.next = add nuw i64 %index, 8
  %38 = icmp eq i64 %index.next, %n.vec
  br i1 %38, label %middle.block, label %vector.body, !llvm.loop !3

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %27, %n.vec
  br i1 %cmp.n, label %._crit_edge, label %.lr.ph3.preheader5

.lr.ph3.preheader5:                               ; preds = %.lr.ph3.preheader, %middle.block
  %.ph = phi i64 [ %13, %.lr.ph3.preheader ], [ %29, %middle.block ]
  br label %.lr.ph3

.lr.ph:                                           ; preds = %.lr.ph, %.lr.ph.preheader.new
  %39 = phi i64 [ 0, %.lr.ph.preheader.new ], [ %63, %.lr.ph ]
  %niter = phi i64 [ 0, %.lr.ph.preheader.new ], [ %niter.next.3, %.lr.ph ]
  %40 = getelementptr float, ptr %1, i64 %39
  %41 = load <4 x float>, ptr %40, align 4
  %42 = fadd <4 x float> %41, splat (float 1.000000e+00)
  %43 = fmul <4 x float> %42, splat (float 2.000000e+00)
  %44 = getelementptr float, ptr %6, i64 %39
  store <4 x float> %43, ptr %44, align 4
  %45 = or disjoint i64 %39, 4
  %46 = getelementptr float, ptr %1, i64 %45
  %47 = load <4 x float>, ptr %46, align 4
  %48 = fadd <4 x float> %47, splat (float 1.000000e+00)
  %49 = fmul <4 x float> %48, splat (float 2.000000e+00)
  %50 = getelementptr float, ptr %6, i64 %45
  store <4 x float> %49, ptr %50, align 4
  %51 = or disjoint i64 %39, 8
  %52 = getelementptr float, ptr %1, i64 %51
  %53 = load <4 x float>, ptr %52, align 4
  %54 = fadd <4 x float> %53, splat (float 1.000000e+00)
  %55 = fmul <4 x float> %54, splat (float 2.000000e+00)
  %56 = getelementptr float, ptr %6, i64 %51
  store <4 x float> %55, ptr %56, align 4
  %57 = or disjoint i64 %39, 12
  %58 = getelementptr float, ptr %1, i64 %57
  %59 = load <4 x float>, ptr %58, align 4
  %60 = fadd <4 x float> %59, splat (float 1.000000e+00)
  %61 = fmul <4 x float> %60, splat (float 2.000000e+00)
  %62 = getelementptr float, ptr %6, i64 %57
  store <4 x float> %61, ptr %62, align 4
  %63 = add nuw nsw i64 %39, 16
  %niter.next.3 = add nuw nsw i64 %niter, 4
  %niter.ncmp.3.not = icmp eq i64 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3.not, label %.preheader.loopexit.unr-lcssa, label %.lr.ph

.lr.ph3:                                          ; preds = %.lr.ph3.preheader5, %.lr.ph3
  %64 = phi i64 [ %70, %.lr.ph3 ], [ %.ph, %.lr.ph3.preheader5 ]
  %65 = getelementptr float, ptr %1, i64 %64
  %66 = load float, ptr %65, align 4
  %67 = fadd float %66, 1.000000e+00
  %68 = fmul float %67, 2.000000e+00
  %69 = getelementptr float, ptr %6, i64 %64
  store float %68, ptr %69, align 4
  %70 = add nsw i64 %64, 1
  %71 = icmp slt i64 %70, %3
  br i1 %71, label %.lr.ph3, label %._crit_edge, !llvm.loop !6

._crit_edge:                                      ; preds = %.lr.ph3, %middle.block, %.preheader
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_elementwise(ptr nocapture readonly %0, ptr nocapture readonly %1) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.unpack223 = ptrtoint ptr %.unpack2 to i64
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.elt12 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack13 = load ptr, ptr %.elt12, align 8
  %.unpack1322 = ptrtoint ptr %.unpack13 to i64
  %3 = and i64 %.unpack6.unpack, -4
  %4 = icmp sgt i64 %.unpack6.unpack, 3
  br i1 %4, label %.lr.ph.i.preheader, label %.preheader.i

.lr.ph.i.preheader:                               ; preds = %2
  %5 = add nsw i64 %3, -1
  %6 = lshr i64 %5, 2
  %7 = add nuw nsw i64 %6, 1
  %xtraiter = and i64 %7, 3
  %8 = icmp ult i64 %5, 12
  br i1 %8, label %.preheader.i.loopexit.unr-lcssa, label %.lr.ph.i.preheader.new

.lr.ph.i.preheader.new:                           ; preds = %.lr.ph.i.preheader
  %unroll_iter = and i64 %7, 9223372036854775804
  br label %.lr.ph.i

.preheader.i.loopexit.unr-lcssa:                  ; preds = %.lr.ph.i, %.lr.ph.i.preheader
  %.unr = phi i64 [ 0, %.lr.ph.i.preheader ], [ %53, %.lr.ph.i ]
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %.preheader.i, label %.lr.ph.i.epil

.lr.ph.i.epil:                                    ; preds = %.preheader.i.loopexit.unr-lcssa, %.lr.ph.i.epil
  %9 = phi i64 [ %15, %.lr.ph.i.epil ], [ %.unr, %.preheader.i.loopexit.unr-lcssa ]
  %epil.iter = phi i64 [ %epil.iter.next, %.lr.ph.i.epil ], [ 0, %.preheader.i.loopexit.unr-lcssa ]
  %10 = getelementptr float, ptr %.unpack2, i64 %9
  %11 = load <4 x float>, ptr %10, align 4
  %12 = fadd <4 x float> %11, splat (float 1.000000e+00)
  %13 = fmul <4 x float> %12, splat (float 2.000000e+00)
  %14 = getelementptr float, ptr %.unpack13, i64 %9
  store <4 x float> %13, ptr %14, align 4
  %15 = add nuw nsw i64 %9, 4
  %epil.iter.next = add i64 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i64 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %.preheader.i, label %.lr.ph.i.epil, !llvm.loop !7

.preheader.i:                                     ; preds = %.preheader.i.loopexit.unr-lcssa, %.lr.ph.i.epil, %2
  %.not.i = icmp eq i64 %3, %.unpack6.unpack
  br i1 %.not.i, label %elementwise.exit, label %.lr.ph3.i.preheader

.lr.ph3.i.preheader:                              ; preds = %.preheader.i
  %16 = or disjoint i64 %3, 1
  %smax = tail call i64 @llvm.smax.i64(i64 %.unpack6.unpack, i64 %16)
  %17 = sub i64 %smax, %3
  %min.iters.check = icmp ult i64 %17, 8
  %18 = sub i64 %.unpack1322, %.unpack223
  %diff.check = icmp ult i64 %18, 32
  %or.cond = select i1 %min.iters.check, i1 true, i1 %diff.check
  br i1 %or.cond, label %.lr.ph3.i.preheader25, label %vector.ph

vector.ph:                                        ; preds = %.lr.ph3.i.preheader
  %n.vec = and i64 %17, -8
  %19 = add i64 %3, %n.vec
  br label %vector.body

vector.body:                                      ; preds = %vector.body, %vector.ph
  %index = phi i64 [ 0, %vector.ph ], [ %index.next, %vector.body ]
  %offset.idx = add i64 %3, %index
  %20 = getelementptr float, ptr %.unpack2, i64 %offset.idx
  %21 = getelementptr i8, ptr %20, i64 16
  %wide.load = load <4 x float>, ptr %20, align 4
  %wide.load24 = load <4 x float>, ptr %21, align 4
  %22 = fadd <4 x float> %wide.load, splat (float 1.000000e+00)
  %23 = fadd <4 x float> %wide.load24, splat (float 1.000000e+00)
  %24 = fmul <4 x float> %22, splat (float 2.000000e+00)
  %25 = fmul <4 x float> %23, splat (float 2.000000e+00)
  %26 = getelementptr float, ptr %.unpack13, i64 %offset.idx
  %27 = getelementptr i8, ptr %26, i64 16
  store <4 x float> %24, ptr %26, align 4
  store <4 x float> %25, ptr %27, align 4
  %index.next = add nuw i64 %index, 8
  %28 = icmp eq i64 %index.next, %n.vec
  br i1 %28, label %middle.block, label %vector.body, !llvm.loop !8

middle.block:                                     ; preds = %vector.body
  %cmp.n = icmp eq i64 %17, %n.vec
  br i1 %cmp.n, label %elementwise.exit, label %.lr.ph3.i.preheader25

.lr.ph3.i.preheader25:                            ; preds = %.lr.ph3.i.preheader, %middle.block
  %.ph = phi i64 [ %3, %.lr.ph3.i.preheader ], [ %19, %middle.block ]
  br label %.lr.ph3.i

.lr.ph.i:                                         ; preds = %.lr.ph.i, %.lr.ph.i.preheader.new
  %29 = phi i64 [ 0, %.lr.ph.i.preheader.new ], [ %53, %.lr.ph.i ]
  %niter = phi i64 [ 0, %.lr.ph.i.preheader.new ], [ %niter.next.3, %.lr.ph.i ]
  %30 = getelementptr float, ptr %.unpack2, i64 %29
  %31 = load <4 x float>, ptr %30, align 4
  %32 = fadd <4 x float> %31, splat (float 1.000000e+00)
  %33 = fmul <4 x float> %32, splat (float 2.000000e+00)
  %34 = getelementptr float, ptr %.unpack13, i64 %29
  store <4 x float> %33, ptr %34, align 4
  %35 = or disjoint i64 %29, 4
  %36 = getelementptr float, ptr %.unpack2, i64 %35
  %37 = load <4 x float>, ptr %36, align 4
  %38 = fadd <4 x float> %37, splat (float 1.000000e+00)
  %39 = fmul <4 x float> %38, splat (float 2.000000e+00)
  %40 = getelementptr float, ptr %.unpack13, i64 %35
  store <4 x float> %39, ptr %40, align 4
  %41 = or disjoint i64 %29, 8
  %42 = getelementptr float, ptr %.unpack2, i64 %41
  %43 = load <4 x float>, ptr %42, align 4
  %44 = fadd <4 x float> %43, splat (float 1.000000e+00)
  %45 = fmul <4 x float> %44, splat (float 2.000000e+00)
  %46 = getelementptr float, ptr %.unpack13, i64 %41
  store <4 x float> %45, ptr %46, align 4
  %47 = or disjoint i64 %29, 12
  %48 = getelementptr float, ptr %.unpack2, i64 %47
  %49 = load <4 x float>, ptr %48, align 4
  %50 = fadd <4 x float> %49, splat (float 1.000000e+00)
  %51 = fmul <4 x float> %50, splat (float 2.000000e+00)
  %52 = getelementptr float, ptr %.unpack13, i64 %47
  store <4 x float> %51, ptr %52, align 4
  %53 = add nuw nsw i64 %29, 16
  %niter.next.3 = add nuw nsw i64 %niter, 4
  %niter.ncmp.3.not = icmp eq i64 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3.not, label %.preheader.i.loopexit.unr-lcssa, label %.lr.ph.i

.lr.ph3.i:                                        ; preds = %.lr.ph3.i.preheader25, %.lr.ph3.i
  %54 = phi i64 [ %60, %.lr.ph3.i ], [ %.ph, %.lr.ph3.i.preheader25 ]
  %55 = getelementptr float, ptr %.unpack2, i64 %54
  %56 = load float, ptr %55, align 4
  %57 = fadd float %56, 1.000000e+00
  %58 = fmul float %57, 2.000000e+00
  %59 = getelementptr float, ptr %.unpack13, i64 %54
  store float %58, ptr %59, align 4
  %60 = add nsw i64 %54, 1
  %61 = icmp slt i64 %60, %.unpack6.unpack
  br i1 %61, label %.lr.ph3.i, label %elementwise.exit, !llvm.loop !9

elementwise.exit:                                 ; preds = %.lr.ph3.i, %middle.block, %.preheader.i
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smax.i64(i64, i64) #2

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #1 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }
attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.unroll.disable"}
!3 = distinct !{!3, !4, !5}
!4 = !{!"llvm.loop.isvectorized", i32 1}
!5 = !{!"llvm.loop.unroll.runtime.disable"}
!6 = distinct !{!6, !4}
!7 = distinct !{!7, !2}
!8 = distinct !{!8, !4, !5}
!9 = distinct !{!9, !4}
