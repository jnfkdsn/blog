; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @plain(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20) local_unnamed_addr #0 {
  %22 = icmp sgt i64 %4, 0
  br label %.preheader2

.preheader2:                                      ; preds = %21, %37
  %23 = phi i64 [ 0, %21 ], [ %38, %37 ]
  %24 = mul nuw nsw i64 %23, %5
  %25 = getelementptr float, ptr %1, i64 %24
  %.idx1 = shl i64 %23, 4
  %invariant.gep5 = getelementptr i8, ptr %15, i64 %.idx1
  br label %.preheader

.preheader:                                       ; preds = %.preheader2, %._crit_edge
  %26 = phi i64 [ 0, %.preheader2 ], [ %36, %._crit_edge ]
  %invariant.gep = getelementptr float, ptr %8, i64 %26
  br i1 %22, label %.lr.ph, label %._crit_edge

.lr.ph:                                           ; preds = %.preheader
  %gep6 = getelementptr float, ptr %invariant.gep5, i64 %26
  %gep4.promoted = load float, ptr %gep6, align 4
  br label %27

27:                                               ; preds = %.lr.ph, %27
  %28 = phi float [ %gep4.promoted, %.lr.ph ], [ %34, %27 ]
  %29 = phi i64 [ 0, %.lr.ph ], [ %35, %27 ]
  %30 = getelementptr float, ptr %25, i64 %29
  %31 = load float, ptr %30, align 4
  %.idx = shl i64 %29, 4
  %gep = getelementptr i8, ptr %invariant.gep, i64 %.idx
  %32 = load float, ptr %gep, align 4
  %33 = fmul float %31, %32
  %34 = fadd float %28, %33
  store float %34, ptr %gep6, align 4
  %35 = add nuw nsw i64 %29, 1
  %exitcond.not = icmp eq i64 %35, %4
  br i1 %exitcond.not, label %._crit_edge, label %27

._crit_edge:                                      ; preds = %27, %.preheader
  %36 = add nuw nsw i64 %26, 1
  %exitcond7.not = icmp eq i64 %36, 4
  br i1 %exitcond7.not, label %37, label %.preheader

37:                                               ; preds = %._crit_edge
  %38 = add nuw nsw i64 %23, 1
  %exitcond8.not = icmp eq i64 %38, 2
  br i1 %exitcond8.not, label %39, label %.preheader2

39:                                               ; preds = %37
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_plain(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.unpack6.elt9 = getelementptr inbounds nuw i8, ptr %0, i64 32
  %.unpack6.unpack10 = load i64, ptr %.unpack6.elt9, align 8
  %.elt7 = getelementptr inbounds nuw i8, ptr %0, i64 40
  %.unpack8.unpack = load i64, ptr %.elt7, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %4 = icmp sgt i64 %.unpack6.unpack10, 0
  br label %.preheader2.i

.preheader2.i:                                    ; preds = %19, %3
  %5 = phi i64 [ 0, %3 ], [ %20, %19 ]
  %6 = mul nuw nsw i64 %5, %.unpack8.unpack
  %7 = getelementptr float, ptr %.unpack2, i64 %6
  %.idx1.i = shl i64 %5, 4
  %invariant.gep5.i = getelementptr i8, ptr %.unpack32, i64 %.idx1.i
  br label %.preheader.i

.preheader.i:                                     ; preds = %._crit_edge.i, %.preheader2.i
  %8 = phi i64 [ 0, %.preheader2.i ], [ %18, %._crit_edge.i ]
  %invariant.gep.i = getelementptr float, ptr %.unpack17, i64 %8
  br i1 %4, label %.lr.ph.i, label %._crit_edge.i

.lr.ph.i:                                         ; preds = %.preheader.i
  %gep6.i = getelementptr float, ptr %invariant.gep5.i, i64 %8
  %gep4.promoted.i = load float, ptr %gep6.i, align 4
  br label %9

9:                                                ; preds = %9, %.lr.ph.i
  %10 = phi float [ %gep4.promoted.i, %.lr.ph.i ], [ %16, %9 ]
  %11 = phi i64 [ 0, %.lr.ph.i ], [ %17, %9 ]
  %12 = getelementptr float, ptr %7, i64 %11
  %13 = load float, ptr %12, align 4
  %.idx.i = shl i64 %11, 4
  %gep.i = getelementptr i8, ptr %invariant.gep.i, i64 %.idx.i
  %14 = load float, ptr %gep.i, align 4
  %15 = fmul float %13, %14
  %16 = fadd float %10, %15
  store float %16, ptr %gep6.i, align 4
  %17 = add nuw nsw i64 %11, 1
  %exitcond.not.i = icmp eq i64 %17, %.unpack6.unpack10
  br i1 %exitcond.not.i, label %._crit_edge.i, label %9

._crit_edge.i:                                    ; preds = %9, %.preheader.i
  %18 = add nuw nsw i64 %8, 1
  %exitcond7.not.i = icmp eq i64 %18, 4
  br i1 %exitcond7.not.i, label %19, label %.preheader.i

19:                                               ; preds = %._crit_edge.i
  %20 = add nuw nsw i64 %5, 1
  %exitcond8.not.i = icmp eq i64 %20, 2
  br i1 %exitcond8.not.i, label %plain.exit, label %.preheader2.i

plain.exit:                                       ; preds = %19
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @single(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20) local_unnamed_addr #0 {
  %22 = icmp sgt i64 %4, 0
  br label %23

23:                                               ; preds = %21, %._crit_edge
  %24 = phi i1 [ true, %21 ], [ false, %._crit_edge ]
  %25 = phi i64 [ 0, %21 ], [ 1, %._crit_edge ]
  %.idx = shl nuw nsw i64 %25, 4
  %26 = getelementptr i8, ptr %15, i64 %.idx
  %27 = load <4 x float>, ptr %26, align 4
  br i1 %22, label %.lr.ph6, label %._crit_edge

.lr.ph6:                                          ; preds = %23
  %28 = mul nuw nsw i64 %25, %5
  %29 = getelementptr float, ptr %1, i64 %28
  br label %31

.loopexit:                                        ; preds = %.lr.ph, %31
  %.lcssa = phi <4 x float> [ %32, %31 ], [ %46, %.lr.ph ]
  %30 = icmp slt i64 %34, %4
  %indvars.iv.next = add i64 %indvars.iv, 2
  br i1 %30, label %31, label %._crit_edge

31:                                               ; preds = %.lr.ph6, %.loopexit
  %indvars.iv = phi i64 [ 2, %.lr.ph6 ], [ %indvars.iv.next, %.loopexit ]
  %32 = phi <4 x float> [ %27, %.lr.ph6 ], [ %.lcssa, %.loopexit ]
  %33 = phi i64 [ 0, %.lr.ph6 ], [ %34, %.loopexit ]
  %umin = tail call i64 @llvm.umin.i64(i64 %4, i64 %indvars.iv)
  %34 = add i64 %33, 2
  %35 = tail call i64 @llvm.umin.i64(i64 %34, i64 %4)
  %36 = icmp slt i64 %33, %35
  br i1 %36, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %31, %.lr.ph
  %37 = phi <4 x float> [ %46, %.lr.ph ], [ %32, %31 ]
  %38 = phi i64 [ %47, %.lr.ph ], [ %33, %31 ]
  %.idx4 = shl i64 %38, 4
  %39 = getelementptr i8, ptr %8, i64 %.idx4
  %40 = load <4 x float>, ptr %39, align 4
  %41 = getelementptr float, ptr %29, i64 %38
  %42 = load float, ptr %41, align 4
  %43 = insertelement <4 x float> poison, float %42, i64 0
  %44 = shufflevector <4 x float> %43, <4 x float> poison, <4 x i32> zeroinitializer
  %45 = fmul <4 x float> %40, %44
  %46 = fadd <4 x float> %37, %45
  %47 = add nsw i64 %38, 1
  %exitcond.not = icmp eq i64 %47, %umin
  br i1 %exitcond.not, label %.loopexit, label %.lr.ph

._crit_edge:                                      ; preds = %.loopexit, %23
  %.lcssa5 = phi <4 x float> [ %27, %23 ], [ %.lcssa, %.loopexit ]
  store <4 x float> %.lcssa5, ptr %26, align 4
  br i1 %24, label %23, label %48

48:                                               ; preds = %._crit_edge
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_single(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.unpack6.elt9 = getelementptr inbounds nuw i8, ptr %0, i64 32
  %.unpack6.unpack10 = load i64, ptr %.unpack6.elt9, align 8
  %.elt7 = getelementptr inbounds nuw i8, ptr %0, i64 40
  %.unpack8.unpack = load i64, ptr %.elt7, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %4 = icmp sgt i64 %.unpack6.unpack10, 0
  br label %5

5:                                                ; preds = %._crit_edge.i, %3
  %6 = phi i1 [ true, %3 ], [ false, %._crit_edge.i ]
  %7 = phi i64 [ 0, %3 ], [ 1, %._crit_edge.i ]
  %.idx.i = shl nuw nsw i64 %7, 4
  %8 = getelementptr i8, ptr %.unpack32, i64 %.idx.i
  %9 = load <4 x float>, ptr %8, align 4
  br i1 %4, label %.lr.ph6.i, label %._crit_edge.i

.lr.ph6.i:                                        ; preds = %5
  %10 = mul nuw nsw i64 %7, %.unpack8.unpack
  %11 = getelementptr float, ptr %.unpack2, i64 %10
  br label %13

.loopexit.i:                                      ; preds = %.lr.ph.i, %13
  %.lcssa.i = phi <4 x float> [ %14, %13 ], [ %28, %.lr.ph.i ]
  %12 = icmp slt i64 %16, %.unpack6.unpack10
  %indvars.iv.next.i = add i64 %indvars.iv.i, 2
  br i1 %12, label %13, label %._crit_edge.i

13:                                               ; preds = %.loopexit.i, %.lr.ph6.i
  %indvars.iv.i = phi i64 [ 2, %.lr.ph6.i ], [ %indvars.iv.next.i, %.loopexit.i ]
  %14 = phi <4 x float> [ %9, %.lr.ph6.i ], [ %.lcssa.i, %.loopexit.i ]
  %15 = phi i64 [ 0, %.lr.ph6.i ], [ %16, %.loopexit.i ]
  %umin.i = tail call i64 @llvm.umin.i64(i64 %.unpack6.unpack10, i64 %indvars.iv.i)
  %16 = add i64 %15, 2
  %17 = tail call i64 @llvm.umin.i64(i64 %16, i64 %.unpack6.unpack10)
  %18 = icmp slt i64 %15, %17
  br i1 %18, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %13, %.lr.ph.i
  %19 = phi <4 x float> [ %28, %.lr.ph.i ], [ %14, %13 ]
  %20 = phi i64 [ %29, %.lr.ph.i ], [ %15, %13 ]
  %.idx4.i = shl i64 %20, 4
  %21 = getelementptr i8, ptr %.unpack17, i64 %.idx4.i
  %22 = load <4 x float>, ptr %21, align 4
  %23 = getelementptr float, ptr %11, i64 %20
  %24 = load float, ptr %23, align 4
  %25 = insertelement <4 x float> poison, float %24, i64 0
  %26 = shufflevector <4 x float> %25, <4 x float> poison, <4 x i32> zeroinitializer
  %27 = fmul <4 x float> %22, %26
  %28 = fadd <4 x float> %19, %27
  %29 = add nsw i64 %20, 1
  %exitcond.not.i = icmp eq i64 %29, %umin.i
  br i1 %exitcond.not.i, label %.loopexit.i, label %.lr.ph.i

._crit_edge.i:                                    ; preds = %.loopexit.i, %5
  %.lcssa5.i = phi <4 x float> [ %9, %5 ], [ %.lcssa.i, %.loopexit.i ]
  store <4 x float> %.lcssa5.i, ptr %8, align 4
  br i1 %6, label %5, label %single.exit

single.exit:                                      ; preds = %._crit_edge.i
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @pair(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20) local_unnamed_addr #0 {
  %22 = load <4 x float>, ptr %15, align 4
  %23 = getelementptr i8, ptr %15, i64 16
  %24 = load <4 x float>, ptr %23, align 4
  %25 = icmp sgt i64 %4, 0
  br i1 %25, label %.lr.ph7, label %._crit_edge

.lr.ph7:                                          ; preds = %21
  %26 = getelementptr float, ptr %1, i64 %5
  br label %28

.loopexit:                                        ; preds = %.lr.ph, %28
  %.lcssa3 = phi <4 x float> [ %30, %28 ], [ %45, %.lr.ph ]
  %.lcssa = phi <4 x float> [ %29, %28 ], [ %51, %.lr.ph ]
  %27 = icmp slt i64 %32, %4
  %indvars.iv.next = add i64 %indvars.iv, 2
  br i1 %27, label %28, label %._crit_edge

28:                                               ; preds = %.lr.ph7, %.loopexit
  %indvars.iv = phi i64 [ 2, %.lr.ph7 ], [ %indvars.iv.next, %.loopexit ]
  %29 = phi <4 x float> [ %24, %.lr.ph7 ], [ %.lcssa, %.loopexit ]
  %30 = phi <4 x float> [ %22, %.lr.ph7 ], [ %.lcssa3, %.loopexit ]
  %31 = phi i64 [ 0, %.lr.ph7 ], [ %32, %.loopexit ]
  %umin = tail call i64 @llvm.umin.i64(i64 %4, i64 %indvars.iv)
  %32 = add i64 %31, 2
  %33 = tail call i64 @llvm.umin.i64(i64 %32, i64 %4)
  %34 = icmp slt i64 %31, %33
  br i1 %34, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %28, %.lr.ph
  %35 = phi <4 x float> [ %51, %.lr.ph ], [ %29, %28 ]
  %36 = phi <4 x float> [ %45, %.lr.ph ], [ %30, %28 ]
  %37 = phi i64 [ %52, %.lr.ph ], [ %31, %28 ]
  %.idx = shl i64 %37, 4
  %38 = getelementptr i8, ptr %8, i64 %.idx
  %39 = load <4 x float>, ptr %38, align 4
  %40 = getelementptr float, ptr %1, i64 %37
  %41 = load float, ptr %40, align 4
  %42 = insertelement <4 x float> poison, float %41, i64 0
  %43 = shufflevector <4 x float> %42, <4 x float> poison, <4 x i32> zeroinitializer
  %44 = fmul <4 x float> %39, %43
  %45 = fadd <4 x float> %36, %44
  %46 = getelementptr float, ptr %26, i64 %37
  %47 = load float, ptr %46, align 4
  %48 = insertelement <4 x float> poison, float %47, i64 0
  %49 = shufflevector <4 x float> %48, <4 x float> poison, <4 x i32> zeroinitializer
  %50 = fmul <4 x float> %39, %49
  %51 = fadd <4 x float> %35, %50
  %52 = add nsw i64 %37, 1
  %exitcond.not = icmp eq i64 %52, %umin
  br i1 %exitcond.not, label %.loopexit, label %.lr.ph

._crit_edge:                                      ; preds = %.loopexit, %21
  %.lcssa5 = phi <4 x float> [ %22, %21 ], [ %.lcssa3, %.loopexit ]
  %.lcssa4 = phi <4 x float> [ %24, %21 ], [ %.lcssa, %.loopexit ]
  store <4 x float> %.lcssa5, ptr %15, align 4
  store <4 x float> %.lcssa4, ptr %23, align 4
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_pair(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.unpack6.elt9 = getelementptr inbounds nuw i8, ptr %0, i64 32
  %.unpack6.unpack10 = load i64, ptr %.unpack6.elt9, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %4 = load <4 x float>, ptr %.unpack32, align 4
  %5 = getelementptr i8, ptr %.unpack32, i64 16
  %6 = load <4 x float>, ptr %5, align 4
  %7 = icmp sgt i64 %.unpack6.unpack10, 0
  br i1 %7, label %.lr.ph7.i, label %pair.exit

.lr.ph7.i:                                        ; preds = %3
  %.elt7 = getelementptr inbounds nuw i8, ptr %0, i64 40
  %.unpack8.unpack = load i64, ptr %.elt7, align 8
  %8 = getelementptr float, ptr %.unpack2, i64 %.unpack8.unpack
  br label %10

.loopexit.i:                                      ; preds = %.lr.ph.i, %10
  %.lcssa3.i = phi <4 x float> [ %12, %10 ], [ %27, %.lr.ph.i ]
  %.lcssa.i = phi <4 x float> [ %11, %10 ], [ %33, %.lr.ph.i ]
  %9 = icmp slt i64 %14, %.unpack6.unpack10
  %indvars.iv.next.i = add i64 %indvars.iv.i, 2
  br i1 %9, label %10, label %pair.exit

10:                                               ; preds = %.loopexit.i, %.lr.ph7.i
  %indvars.iv.i = phi i64 [ 2, %.lr.ph7.i ], [ %indvars.iv.next.i, %.loopexit.i ]
  %11 = phi <4 x float> [ %6, %.lr.ph7.i ], [ %.lcssa.i, %.loopexit.i ]
  %12 = phi <4 x float> [ %4, %.lr.ph7.i ], [ %.lcssa3.i, %.loopexit.i ]
  %13 = phi i64 [ 0, %.lr.ph7.i ], [ %14, %.loopexit.i ]
  %umin.i = tail call i64 @llvm.umin.i64(i64 %.unpack6.unpack10, i64 %indvars.iv.i)
  %14 = add i64 %13, 2
  %15 = tail call i64 @llvm.umin.i64(i64 %14, i64 %.unpack6.unpack10)
  %16 = icmp slt i64 %13, %15
  br i1 %16, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %10, %.lr.ph.i
  %17 = phi <4 x float> [ %33, %.lr.ph.i ], [ %11, %10 ]
  %18 = phi <4 x float> [ %27, %.lr.ph.i ], [ %12, %10 ]
  %19 = phi i64 [ %34, %.lr.ph.i ], [ %13, %10 ]
  %.idx.i = shl i64 %19, 4
  %20 = getelementptr i8, ptr %.unpack17, i64 %.idx.i
  %21 = load <4 x float>, ptr %20, align 4
  %22 = getelementptr float, ptr %.unpack2, i64 %19
  %23 = load float, ptr %22, align 4
  %24 = insertelement <4 x float> poison, float %23, i64 0
  %25 = shufflevector <4 x float> %24, <4 x float> poison, <4 x i32> zeroinitializer
  %26 = fmul <4 x float> %21, %25
  %27 = fadd <4 x float> %18, %26
  %28 = getelementptr float, ptr %8, i64 %19
  %29 = load float, ptr %28, align 4
  %30 = insertelement <4 x float> poison, float %29, i64 0
  %31 = shufflevector <4 x float> %30, <4 x float> poison, <4 x i32> zeroinitializer
  %32 = fmul <4 x float> %21, %31
  %33 = fadd <4 x float> %17, %32
  %34 = add nsw i64 %19, 1
  %exitcond.not.i = icmp eq i64 %34, %umin.i
  br i1 %exitcond.not.i, label %.loopexit.i, label %.lr.ph.i

pair.exit:                                        ; preds = %.loopexit.i, %3
  %.lcssa5.i = phi <4 x float> [ %4, %3 ], [ %.lcssa3.i, %.loopexit.i ]
  %.lcssa4.i = phi <4 x float> [ %6, %3 ], [ %.lcssa.i, %.loopexit.i ]
  store <4 x float> %.lcssa5.i, ptr %.unpack32, align 4
  store <4 x float> %.lcssa4.i, ptr %5, align 4
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @columns(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20) local_unnamed_addr #0 {
  %22 = load <4 x float>, ptr %15, align 4
  %23 = getelementptr i8, ptr %15, i64 16
  %24 = load <4 x float>, ptr %23, align 4
  %25 = icmp sgt i64 %4, 0
  br i1 %25, label %.lr.ph8, label %._crit_edge

.lr.ph8:                                          ; preds = %21
  %26 = getelementptr float, ptr %8, i64 %12
  %.idx = shl i64 %12, 3
  %27 = getelementptr i8, ptr %8, i64 %.idx
  %.idx3 = mul i64 %12, 12
  %28 = getelementptr i8, ptr %8, i64 %.idx3
  %29 = getelementptr float, ptr %1, i64 %5
  br label %31

.loopexit:                                        ; preds = %.lr.ph, %31
  %.lcssa4 = phi <4 x float> [ %33, %31 ], [ %58, %.lr.ph ]
  %.lcssa = phi <4 x float> [ %32, %31 ], [ %64, %.lr.ph ]
  %30 = icmp slt i64 %35, %4
  %indvars.iv.next = add i64 %indvars.iv, 2
  br i1 %30, label %31, label %._crit_edge

31:                                               ; preds = %.lr.ph8, %.loopexit
  %indvars.iv = phi i64 [ 2, %.lr.ph8 ], [ %indvars.iv.next, %.loopexit ]
  %32 = phi <4 x float> [ %24, %.lr.ph8 ], [ %.lcssa, %.loopexit ]
  %33 = phi <4 x float> [ %22, %.lr.ph8 ], [ %.lcssa4, %.loopexit ]
  %34 = phi i64 [ 0, %.lr.ph8 ], [ %35, %.loopexit ]
  %umin = tail call i64 @llvm.umin.i64(i64 %4, i64 %indvars.iv)
  %35 = add i64 %34, 2
  %36 = tail call i64 @llvm.umin.i64(i64 %35, i64 %4)
  %37 = icmp slt i64 %34, %36
  br i1 %37, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %31, %.lr.ph
  %38 = phi <4 x float> [ %64, %.lr.ph ], [ %32, %31 ]
  %39 = phi <4 x float> [ %58, %.lr.ph ], [ %33, %31 ]
  %40 = phi i64 [ %65, %.lr.ph ], [ %34, %31 ]
  %41 = getelementptr float, ptr %8, i64 %40
  %42 = load float, ptr %41, align 4
  %43 = getelementptr float, ptr %26, i64 %40
  %44 = load float, ptr %43, align 4
  %45 = getelementptr float, ptr %27, i64 %40
  %46 = load float, ptr %45, align 4
  %47 = getelementptr float, ptr %28, i64 %40
  %48 = load float, ptr %47, align 4
  %49 = insertelement <4 x float> poison, float %42, i64 0
  %50 = insertelement <4 x float> %49, float %44, i64 1
  %51 = insertelement <4 x float> %50, float %46, i64 2
  %52 = insertelement <4 x float> %51, float %48, i64 3
  %53 = getelementptr float, ptr %1, i64 %40
  %54 = load float, ptr %53, align 4
  %55 = insertelement <4 x float> poison, float %54, i64 0
  %56 = shufflevector <4 x float> %55, <4 x float> poison, <4 x i32> zeroinitializer
  %57 = fmul <4 x float> %52, %56
  %58 = fadd <4 x float> %39, %57
  %59 = getelementptr float, ptr %29, i64 %40
  %60 = load float, ptr %59, align 4
  %61 = insertelement <4 x float> poison, float %60, i64 0
  %62 = shufflevector <4 x float> %61, <4 x float> poison, <4 x i32> zeroinitializer
  %63 = fmul <4 x float> %52, %62
  %64 = fadd <4 x float> %38, %63
  %65 = add nsw i64 %40, 1
  %exitcond.not = icmp eq i64 %65, %umin
  br i1 %exitcond.not, label %.loopexit, label %.lr.ph

._crit_edge:                                      ; preds = %.loopexit, %21
  %.lcssa6 = phi <4 x float> [ %22, %21 ], [ %.lcssa4, %.loopexit ]
  %.lcssa5 = phi <4 x float> [ %24, %21 ], [ %.lcssa, %.loopexit ]
  store <4 x float> %.lcssa6, ptr %15, align 4
  store <4 x float> %.lcssa5, ptr %23, align 4
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_columns(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2) local_unnamed_addr #1 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.unpack6.elt9 = getelementptr inbounds nuw i8, ptr %0, i64 32
  %.unpack6.unpack10 = load i64, ptr %.unpack6.elt9, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %4 = load <4 x float>, ptr %.unpack32, align 4
  %5 = getelementptr i8, ptr %.unpack32, i64 16
  %6 = load <4 x float>, ptr %5, align 4
  %7 = icmp sgt i64 %.unpack6.unpack10, 0
  br i1 %7, label %.lr.ph8.i, label %columns.exit

.lr.ph8.i:                                        ; preds = %3
  %.elt22 = getelementptr inbounds nuw i8, ptr %1, i64 40
  %.unpack23.unpack = load i64, ptr %.elt22, align 8
  %.elt7 = getelementptr inbounds nuw i8, ptr %0, i64 40
  %.unpack8.unpack = load i64, ptr %.elt7, align 8
  %8 = getelementptr float, ptr %.unpack17, i64 %.unpack23.unpack
  %.idx.i = shl i64 %.unpack23.unpack, 3
  %9 = getelementptr i8, ptr %.unpack17, i64 %.idx.i
  %.idx3.i = mul i64 %.unpack23.unpack, 12
  %10 = getelementptr i8, ptr %.unpack17, i64 %.idx3.i
  %11 = getelementptr float, ptr %.unpack2, i64 %.unpack8.unpack
  br label %13

.loopexit.i:                                      ; preds = %.lr.ph.i, %13
  %.lcssa4.i = phi <4 x float> [ %15, %13 ], [ %40, %.lr.ph.i ]
  %.lcssa.i = phi <4 x float> [ %14, %13 ], [ %46, %.lr.ph.i ]
  %12 = icmp slt i64 %17, %.unpack6.unpack10
  %indvars.iv.next.i = add i64 %indvars.iv.i, 2
  br i1 %12, label %13, label %columns.exit

13:                                               ; preds = %.loopexit.i, %.lr.ph8.i
  %indvars.iv.i = phi i64 [ 2, %.lr.ph8.i ], [ %indvars.iv.next.i, %.loopexit.i ]
  %14 = phi <4 x float> [ %6, %.lr.ph8.i ], [ %.lcssa.i, %.loopexit.i ]
  %15 = phi <4 x float> [ %4, %.lr.ph8.i ], [ %.lcssa4.i, %.loopexit.i ]
  %16 = phi i64 [ 0, %.lr.ph8.i ], [ %17, %.loopexit.i ]
  %umin.i = tail call i64 @llvm.umin.i64(i64 %.unpack6.unpack10, i64 %indvars.iv.i)
  %17 = add i64 %16, 2
  %18 = tail call i64 @llvm.umin.i64(i64 %17, i64 %.unpack6.unpack10)
  %19 = icmp slt i64 %16, %18
  br i1 %19, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %13, %.lr.ph.i
  %20 = phi <4 x float> [ %46, %.lr.ph.i ], [ %14, %13 ]
  %21 = phi <4 x float> [ %40, %.lr.ph.i ], [ %15, %13 ]
  %22 = phi i64 [ %47, %.lr.ph.i ], [ %16, %13 ]
  %23 = getelementptr float, ptr %.unpack17, i64 %22
  %24 = load float, ptr %23, align 4
  %25 = getelementptr float, ptr %8, i64 %22
  %26 = load float, ptr %25, align 4
  %27 = getelementptr float, ptr %9, i64 %22
  %28 = load float, ptr %27, align 4
  %29 = getelementptr float, ptr %10, i64 %22
  %30 = load float, ptr %29, align 4
  %31 = insertelement <4 x float> poison, float %24, i64 0
  %32 = insertelement <4 x float> %31, float %26, i64 1
  %33 = insertelement <4 x float> %32, float %28, i64 2
  %34 = insertelement <4 x float> %33, float %30, i64 3
  %35 = getelementptr float, ptr %.unpack2, i64 %22
  %36 = load float, ptr %35, align 4
  %37 = insertelement <4 x float> poison, float %36, i64 0
  %38 = shufflevector <4 x float> %37, <4 x float> poison, <4 x i32> zeroinitializer
  %39 = fmul <4 x float> %34, %38
  %40 = fadd <4 x float> %21, %39
  %41 = getelementptr float, ptr %11, i64 %22
  %42 = load float, ptr %41, align 4
  %43 = insertelement <4 x float> poison, float %42, i64 0
  %44 = shufflevector <4 x float> %43, <4 x float> poison, <4 x i32> zeroinitializer
  %45 = fmul <4 x float> %34, %44
  %46 = fadd <4 x float> %20, %45
  %47 = add nsw i64 %22, 1
  %exitcond.not.i = icmp eq i64 %47, %umin.i
  br i1 %exitcond.not.i, label %.loopexit.i, label %.lr.ph.i

columns.exit:                                     ; preds = %.loopexit.i, %3
  %.lcssa6.i = phi <4 x float> [ %4, %3 ], [ %.lcssa4.i, %.loopexit.i ]
  %.lcssa5.i = phi <4 x float> [ %6, %3 ], [ %.lcssa.i, %.loopexit.i ]
  store <4 x float> %.lcssa6.i, ptr %.unpack32, align 4
  store <4 x float> %.lcssa5.i, ptr %5, align 4
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.umin.i64(i64, i64) #2

attributes #0 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #1 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) "target-cpu"="x86-64" }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
