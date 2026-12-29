; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #0

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #1

; Function Attrs: nounwind
define void @whole(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture writeonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13) local_unnamed_addr #2 {
  %15 = shl i64 %3, 2
  %.idx = mul i64 %15, %4
  %16 = add i64 %.idx, 64
  %17 = tail call ptr @malloc(i64 %16)
  %18 = ptrtoint ptr %17 to i64
  %19 = add i64 %18, 63
  %20 = and i64 %19, -64
  %21 = inttoptr i64 %20 to ptr
  %22 = add i64 %15, 64
  %23 = tail call ptr @malloc(i64 %22)
  %24 = ptrtoint ptr %23 to i64
  %25 = add i64 %24, 63
  %26 = and i64 %25, -64
  %27 = inttoptr i64 %26 to ptr
  %28 = icmp sgt i64 %3, 0
  br i1 %28, label %.lr.ph, label %._crit_edge25

.preheader14.lr.ph:                               ; preds = %.lr.ph
  %29 = icmp sgt i64 %4, 0
  br label %.preheader14

.lr.ph:                                           ; preds = %14, %.lr.ph
  %30 = phi i64 [ %32, %.lr.ph ], [ 0, %14 ]
  %31 = getelementptr float, ptr %27, i64 %30
  store float 0xFFF8000000000000, ptr %31, align 4
  %32 = add nuw nsw i64 %30, 1
  %exitcond.not = icmp eq i64 %32, %3
  br i1 %exitcond.not, label %.preheader14.lr.ph, label %.lr.ph

.preheader14:                                     ; preds = %.preheader14.lr.ph, %._crit_edge
  %33 = phi i64 [ 0, %.preheader14.lr.ph ], [ %45, %._crit_edge ]
  br i1 %29, label %.lr.ph16, label %._crit_edge

.lr.ph16:                                         ; preds = %.preheader14
  %34 = mul i64 %33, %5
  %35 = getelementptr float, ptr %1, i64 %34
  %36 = getelementptr float, ptr %27, i64 %33
  %.promoted = load float, ptr %36, align 4
  br label %38

.preheader12.lr.ph:                               ; preds = %._crit_edge
  %37 = icmp sgt i64 %4, 0
  br label %.preheader12

38:                                               ; preds = %.lr.ph16, %38
  %39 = phi float [ %.promoted, %.lr.ph16 ], [ %43, %38 ]
  %40 = phi i64 [ 0, %.lr.ph16 ], [ %44, %38 ]
  %41 = getelementptr float, ptr %35, i64 %40
  %42 = load float, ptr %41, align 4
  %43 = tail call float @llvm.maxnum.f32(float %42, float %39)
  store float %43, ptr %36, align 4
  %44 = add nuw nsw i64 %40, 1
  %exitcond26.not = icmp eq i64 %44, %4
  br i1 %exitcond26.not, label %._crit_edge, label %38

._crit_edge:                                      ; preds = %38, %.preheader14
  %45 = add nuw nsw i64 %33, 1
  %exitcond27.not = icmp eq i64 %45, %3
  br i1 %exitcond27.not, label %.preheader12.lr.ph, label %.preheader14

.preheader12:                                     ; preds = %.preheader12.lr.ph, %._crit_edge18
  %46 = phi i64 [ 0, %.preheader12.lr.ph ], [ %61, %._crit_edge18 ]
  br i1 %37, label %.lr.ph17, label %._crit_edge18

.lr.ph17:                                         ; preds = %.preheader12
  %47 = mul i64 %46, %5
  %48 = getelementptr float, ptr %1, i64 %47
  %49 = getelementptr float, ptr %27, i64 %46
  %50 = mul i64 %46, %4
  %51 = getelementptr float, ptr %21, i64 %50
  br label %52

52:                                               ; preds = %.lr.ph17, %52
  %53 = phi i64 [ 0, %.lr.ph17 ], [ %60, %52 ]
  %54 = getelementptr float, ptr %48, i64 %53
  %55 = load float, ptr %54, align 4
  %56 = load float, ptr %49, align 4
  %57 = fsub float %55, %56
  %58 = tail call float @llvm.exp.f32(float %57)
  %59 = getelementptr float, ptr %51, i64 %53
  store float %58, ptr %59, align 4
  %60 = add nuw nsw i64 %53, 1
  %exitcond28.not = icmp eq i64 %60, %4
  br i1 %exitcond28.not, label %._crit_edge18, label %52

._crit_edge18:                                    ; preds = %52, %.preheader12
  %61 = add nuw nsw i64 %46, 1
  %exitcond29.not = icmp eq i64 %61, %3
  br i1 %exitcond29.not, label %.preheader9.lr.ph, label %.preheader12

.preheader9.lr.ph:                                ; preds = %._crit_edge18
  tail call void @llvm.memset.p0.i64(ptr align 64 %27, i8 0, i64 %15, i1 false)
  %62 = icmp sgt i64 %4, 0
  br label %.preheader9

.preheader9:                                      ; preds = %.preheader9.lr.ph, %._crit_edge21
  %63 = phi i64 [ 0, %.preheader9.lr.ph ], [ %75, %._crit_edge21 ]
  br i1 %62, label %.lr.ph20, label %._crit_edge21

.lr.ph20:                                         ; preds = %.preheader9
  %64 = mul i64 %63, %4
  %65 = getelementptr float, ptr %21, i64 %64
  %66 = getelementptr float, ptr %27, i64 %63
  %.promoted22 = load float, ptr %66, align 4
  br label %68

.preheader.lr.ph:                                 ; preds = %._crit_edge21
  %67 = icmp sgt i64 %4, 0
  br label %.preheader

68:                                               ; preds = %.lr.ph20, %68
  %69 = phi float [ %.promoted22, %.lr.ph20 ], [ %73, %68 ]
  %70 = phi i64 [ 0, %.lr.ph20 ], [ %74, %68 ]
  %71 = getelementptr float, ptr %65, i64 %70
  %72 = load float, ptr %71, align 4
  %73 = fadd float %72, %69
  store float %73, ptr %66, align 4
  %74 = add nuw nsw i64 %70, 1
  %exitcond30.not = icmp eq i64 %74, %4
  br i1 %exitcond30.not, label %._crit_edge21, label %68

._crit_edge21:                                    ; preds = %68, %.preheader9
  %75 = add nuw nsw i64 %63, 1
  %exitcond31.not = icmp eq i64 %75, %3
  br i1 %exitcond31.not, label %.preheader.lr.ph, label %.preheader9

.preheader:                                       ; preds = %.preheader.lr.ph, %._crit_edge24
  %76 = phi i64 [ 0, %.preheader.lr.ph ], [ %87, %._crit_edge24 ]
  br i1 %67, label %.lr.ph23, label %._crit_edge24

.lr.ph23:                                         ; preds = %.preheader
  %77 = mul i64 %76, %4
  %78 = getelementptr float, ptr %21, i64 %77
  %79 = getelementptr float, ptr %27, i64 %76
  br label %80

80:                                               ; preds = %.lr.ph23, %80
  %81 = phi i64 [ 0, %.lr.ph23 ], [ %86, %80 ]
  %82 = getelementptr float, ptr %78, i64 %81
  %83 = load float, ptr %82, align 4
  %84 = load float, ptr %79, align 4
  %85 = fdiv float %83, %84
  store float %85, ptr %82, align 4
  %86 = add nuw nsw i64 %81, 1
  %exitcond32.not = icmp eq i64 %86, %4
  br i1 %exitcond32.not, label %._crit_edge24, label %80

._crit_edge24:                                    ; preds = %80, %.preheader
  %87 = add nuw nsw i64 %76, 1
  %exitcond33.not = icmp eq i64 %87, %3
  br i1 %exitcond33.not, label %._crit_edge25, label %.preheader

._crit_edge25:                                    ; preds = %._crit_edge24, %14
  %88 = getelementptr float, ptr %8, i64 %9
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %88, ptr align 64 %21, i64 %.idx, i1 false)
  tail call void @free(ptr %17)
  tail call void @free(ptr %23)
  ret void
}

; Function Attrs: nounwind
define void @_mlir_ciface_whole(ptr nocapture readonly %0, ptr nocapture readonly %1) local_unnamed_addr #2 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.unpack6.elt9 = getelementptr inbounds nuw i8, ptr %0, i64 32
  %.unpack6.unpack10 = load i64, ptr %.unpack6.elt9, align 8
  %.elt7 = getelementptr inbounds nuw i8, ptr %0, i64 40
  %.unpack8.unpack = load i64, ptr %.elt7, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt18 = getelementptr inbounds nuw i8, ptr %1, i64 16
  %.unpack19 = load i64, ptr %.elt18, align 8
  tail call void @whole(ptr poison, ptr %.unpack2, i64 poison, i64 %.unpack6.unpack, i64 %.unpack6.unpack10, i64 %.unpack8.unpack, i64 poison, ptr poison, ptr %.unpack17, i64 %.unpack19, i64 poison, i64 poison, i64 poison, i64 poison)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.exp.f32(float) #4

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.maxnum.f32(float, float) #4

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #5

attributes #0 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "target-cpu"="x86-64" }
attributes #1 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "target-cpu"="x86-64" }
attributes #2 = { nounwind "target-cpu"="x86-64" }
attributes #3 = { mustprogress nocallback nofree nounwind willreturn memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #4 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) "target-cpu"="x86-64" }
attributes #5 = { nocallback nofree nounwind willreturn memory(argmem: write) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
