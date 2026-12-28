; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @elementwise(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, ptr nocapture readnone %5, ptr nocapture writeonly %6, i64 %7, i64 %8, i64 %9) local_unnamed_addr #0 {
  %11 = icmp sgt i64 %3, 0
  br i1 %11, label %.lr.ph.preheader, label %._crit_edge

.lr.ph.preheader:                                 ; preds = %10
  %xtraiter = and i64 %3, 3
  %12 = icmp ult i64 %3, 4
  br i1 %12, label %._crit_edge.loopexit.unr-lcssa, label %.lr.ph.preheader.new

.lr.ph.preheader.new:                             ; preds = %.lr.ph.preheader
  %unroll_iter = and i64 %3, 9223372036854775804
  br label %.lr.ph

.lr.ph:                                           ; preds = %.lr.ph, %.lr.ph.preheader.new
  %13 = phi i64 [ 0, %.lr.ph.preheader.new ], [ %37, %.lr.ph ]
  %niter = phi i64 [ 0, %.lr.ph.preheader.new ], [ %niter.next.3, %.lr.ph ]
  %14 = getelementptr float, ptr %1, i64 %13
  %15 = load float, ptr %14, align 4
  %16 = fadd float %15, 1.000000e+00
  %17 = fmul float %16, 2.000000e+00
  %18 = getelementptr float, ptr %6, i64 %13
  store float %17, ptr %18, align 4
  %19 = or disjoint i64 %13, 1
  %20 = getelementptr float, ptr %1, i64 %19
  %21 = load float, ptr %20, align 4
  %22 = fadd float %21, 1.000000e+00
  %23 = fmul float %22, 2.000000e+00
  %24 = getelementptr float, ptr %6, i64 %19
  store float %23, ptr %24, align 4
  %25 = or disjoint i64 %13, 2
  %26 = getelementptr float, ptr %1, i64 %25
  %27 = load float, ptr %26, align 4
  %28 = fadd float %27, 1.000000e+00
  %29 = fmul float %28, 2.000000e+00
  %30 = getelementptr float, ptr %6, i64 %25
  store float %29, ptr %30, align 4
  %31 = or disjoint i64 %13, 3
  %32 = getelementptr float, ptr %1, i64 %31
  %33 = load float, ptr %32, align 4
  %34 = fadd float %33, 1.000000e+00
  %35 = fmul float %34, 2.000000e+00
  %36 = getelementptr float, ptr %6, i64 %31
  store float %35, ptr %36, align 4
  %37 = add nuw nsw i64 %13, 4
  %niter.next.3 = add i64 %niter, 4
  %niter.ncmp.3 = icmp eq i64 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3, label %._crit_edge.loopexit.unr-lcssa, label %.lr.ph

._crit_edge.loopexit.unr-lcssa:                   ; preds = %.lr.ph, %.lr.ph.preheader
  %.unr = phi i64 [ 0, %.lr.ph.preheader ], [ %37, %.lr.ph ]
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %._crit_edge, label %.lr.ph.epil

.lr.ph.epil:                                      ; preds = %._crit_edge.loopexit.unr-lcssa, %.lr.ph.epil
  %38 = phi i64 [ %44, %.lr.ph.epil ], [ %.unr, %._crit_edge.loopexit.unr-lcssa ]
  %epil.iter = phi i64 [ %epil.iter.next, %.lr.ph.epil ], [ 0, %._crit_edge.loopexit.unr-lcssa ]
  %39 = getelementptr float, ptr %1, i64 %38
  %40 = load float, ptr %39, align 4
  %41 = fadd float %40, 1.000000e+00
  %42 = fmul float %41, 2.000000e+00
  %43 = getelementptr float, ptr %6, i64 %38
  store float %42, ptr %43, align 4
  %44 = add nuw nsw i64 %38, 1
  %epil.iter.next = add i64 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i64 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %._crit_edge, label %.lr.ph.epil, !llvm.loop !1

._crit_edge:                                      ; preds = %._crit_edge.loopexit.unr-lcssa, %.lr.ph.epil, %10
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
  %xtraiter = and i64 %.unpack6.unpack, 3
  %4 = icmp ult i64 %.unpack6.unpack, 4
  br i1 %4, label %elementwise.exit.loopexit.unr-lcssa, label %.lr.ph.i.preheader.new

.lr.ph.i.preheader.new:                           ; preds = %.lr.ph.i.preheader
  %unroll_iter = and i64 %.unpack6.unpack, 9223372036854775804
  br label %.lr.ph.i

.lr.ph.i:                                         ; preds = %.lr.ph.i, %.lr.ph.i.preheader.new
  %5 = phi i64 [ 0, %.lr.ph.i.preheader.new ], [ %29, %.lr.ph.i ]
  %niter = phi i64 [ 0, %.lr.ph.i.preheader.new ], [ %niter.next.3, %.lr.ph.i ]
  %6 = getelementptr float, ptr %.unpack2, i64 %5
  %7 = load float, ptr %6, align 4
  %8 = fadd float %7, 1.000000e+00
  %9 = fmul float %8, 2.000000e+00
  %10 = getelementptr float, ptr %.unpack13, i64 %5
  store float %9, ptr %10, align 4
  %11 = or disjoint i64 %5, 1
  %12 = getelementptr float, ptr %.unpack2, i64 %11
  %13 = load float, ptr %12, align 4
  %14 = fadd float %13, 1.000000e+00
  %15 = fmul float %14, 2.000000e+00
  %16 = getelementptr float, ptr %.unpack13, i64 %11
  store float %15, ptr %16, align 4
  %17 = or disjoint i64 %5, 2
  %18 = getelementptr float, ptr %.unpack2, i64 %17
  %19 = load float, ptr %18, align 4
  %20 = fadd float %19, 1.000000e+00
  %21 = fmul float %20, 2.000000e+00
  %22 = getelementptr float, ptr %.unpack13, i64 %17
  store float %21, ptr %22, align 4
  %23 = or disjoint i64 %5, 3
  %24 = getelementptr float, ptr %.unpack2, i64 %23
  %25 = load float, ptr %24, align 4
  %26 = fadd float %25, 1.000000e+00
  %27 = fmul float %26, 2.000000e+00
  %28 = getelementptr float, ptr %.unpack13, i64 %23
  store float %27, ptr %28, align 4
  %29 = add nuw nsw i64 %5, 4
  %niter.next.3 = add i64 %niter, 4
  %niter.ncmp.3 = icmp eq i64 %niter.next.3, %unroll_iter
  br i1 %niter.ncmp.3, label %elementwise.exit.loopexit.unr-lcssa, label %.lr.ph.i

elementwise.exit.loopexit.unr-lcssa:              ; preds = %.lr.ph.i, %.lr.ph.i.preheader
  %.unr = phi i64 [ 0, %.lr.ph.i.preheader ], [ %29, %.lr.ph.i ]
  %lcmp.mod.not = icmp eq i64 %xtraiter, 0
  br i1 %lcmp.mod.not, label %elementwise.exit, label %.lr.ph.i.epil

.lr.ph.i.epil:                                    ; preds = %elementwise.exit.loopexit.unr-lcssa, %.lr.ph.i.epil
  %30 = phi i64 [ %36, %.lr.ph.i.epil ], [ %.unr, %elementwise.exit.loopexit.unr-lcssa ]
  %epil.iter = phi i64 [ %epil.iter.next, %.lr.ph.i.epil ], [ 0, %elementwise.exit.loopexit.unr-lcssa ]
  %31 = getelementptr float, ptr %.unpack2, i64 %30
  %32 = load float, ptr %31, align 4
  %33 = fadd float %32, 1.000000e+00
  %34 = fmul float %33, 2.000000e+00
  %35 = getelementptr float, ptr %.unpack13, i64 %30
  store float %34, ptr %35, align 4
  %36 = add nuw nsw i64 %30, 1
  %epil.iter.next = add i64 %epil.iter, 1
  %epil.iter.cmp.not = icmp eq i64 %epil.iter.next, %xtraiter
  br i1 %epil.iter.cmp.not, label %elementwise.exit, label %.lr.ph.i.epil, !llvm.loop !3

elementwise.exit:                                 ; preds = %elementwise.exit.loopexit.unr-lcssa, %.lr.ph.i.epil, %2
  ret void
}

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #1 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.unroll.disable"}
!3 = distinct !{!3, !2}
