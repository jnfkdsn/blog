; ModuleID = '<stdin>'
source_filename = "LLVMDialectModule"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite)
declare void @free(ptr allocptr nocapture noundef) local_unnamed_addr #0

; Function Attrs: mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite)
declare noalias noundef ptr @malloc(i64 noundef) local_unnamed_addr #1

; Function Attrs: nofree norecurse nosync nounwind memory(argmem: readwrite)
define void @table(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture readonly %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr nocapture readnone %21, ptr nocapture readonly %22, i64 %23, i64 %24, i64 %25, ptr nocapture readnone %26, ptr nocapture readonly %27, i64 %28, i64 %29, i64 %30, ptr nocapture readnone %31, ptr nocapture writeonly %32, i64 %33, i64 %34, i64 %35, i64 %36, i64 %37, ptr nocapture readnone %38, ptr nocapture %39, i64 %40, i64 %41, i64 %42, i64 %43, i64 %44) local_unnamed_addr #2 {
  %46 = icmp sgt i64 %3, 0
  br i1 %46, label %.lr.ph23, label %._crit_edge27

.lr.ph23:                                         ; preds = %45
  %47 = icmp sgt i64 %10, 0
  %48 = shl i64 %43, 2
  %49 = shl nuw i64 %10, 2
  br label %51

.preheader.lr.ph:                                 ; preds = %.loopexit
  %50 = icmp sgt i64 %10, 0
  br label %.preheader

51:                                               ; preds = %.lr.ph23, %.loopexit
  %52 = phi i64 [ 0, %.lr.ph23 ], [ %102, %.loopexit ]
  %53 = mul i64 %48, %52
  %scevgep = getelementptr i8, ptr %39, i64 %53
  %54 = getelementptr i32, ptr %27, i64 %52
  %55 = load i32, ptr %54, align 4
  %56 = sext i32 %55 to i64
  br i1 %47, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %51
  %57 = mul i64 %52, %43
  %58 = getelementptr float, ptr %39, i64 %57
  %.idx28 = shl i64 %52, 4
  %invariant.gep = getelementptr i8, ptr %1, i64 %.idx28
  br label %59

59:                                               ; preds = %.lr.ph, %77
  %60 = phi float [ 0xFFF0000000000000, %.lr.ph ], [ %80, %77 ]
  %61 = phi i64 [ 0, %.lr.ph ], [ %81, %77 ]
  %62 = icmp ult i64 %61, %56
  %63 = getelementptr i8, ptr %22, i64 %61
  %64 = load i8, ptr %63, align 1
  %65 = icmp ne i8 %64, 0
  %66 = and i1 %62, %65
  br i1 %66, label %.preheader10, label %77

.preheader10:                                     ; preds = %59
  %.idx29 = shl i64 %61, 4
  %invariant.gep47 = getelementptr i8, ptr %8, i64 %.idx29
  br label %67

67:                                               ; preds = %.preheader10, %67
  %68 = phi float [ 0.000000e+00, %.preheader10 ], [ %73, %67 ]
  %69 = phi i64 [ 0, %.preheader10 ], [ %74, %67 ]
  %gep = getelementptr float, ptr %invariant.gep, i64 %69
  %70 = load float, ptr %gep, align 4
  %gep48 = getelementptr float, ptr %invariant.gep47, i64 %69
  %71 = load float, ptr %gep48, align 4
  %72 = fmul float %70, %71
  %73 = fadd float %68, %72
  %74 = add nuw nsw i64 %69, 1
  %exitcond.not = icmp eq i64 %74, 4
  br i1 %exitcond.not, label %75, label %67

75:                                               ; preds = %67
  %76 = fmul float %73, 5.000000e-01
  br label %77

77:                                               ; preds = %75, %59
  %78 = phi float [ %76, %75 ], [ 0xFFF0000000000000, %59 ]
  %79 = getelementptr float, ptr %58, i64 %61
  store float %78, ptr %79, align 4
  %80 = tail call float @llvm.maxnum.f32(float %60, float %78)
  %81 = add nuw nsw i64 %61, 1
  %exitcond35.not = icmp eq i64 %81, %10
  br i1 %exitcond35.not, label %._crit_edge, label %59

._crit_edge:                                      ; preds = %77
  %82 = fcmp ueq float %80, 0xFFF0000000000000
  br i1 %82, label %.lr.ph21, label %.lr.ph18

.lr.ph18:                                         ; preds = %._crit_edge
  %83 = mul i64 %52, %43
  %84 = getelementptr float, ptr %39, i64 %83
  br label %87

.lr.ph21:                                         ; preds = %._crit_edge
  tail call void @llvm.memset.p0.i64(ptr align 4 %scevgep, i8 0, i64 %49, i1 false)
  br label %.loopexit

.lr.ph20:                                         ; preds = %87
  %85 = mul i64 %52, %43
  %86 = getelementptr float, ptr %39, i64 %85
  br label %96

87:                                               ; preds = %.lr.ph18, %87
  %88 = phi float [ 0.000000e+00, %.lr.ph18 ], [ %94, %87 ]
  %89 = phi i64 [ 0, %.lr.ph18 ], [ %95, %87 ]
  %90 = getelementptr float, ptr %84, i64 %89
  %91 = load float, ptr %90, align 4
  %92 = fsub float %91, %80
  %93 = tail call float @llvm.exp.f32(float %92)
  store float %93, ptr %90, align 4
  %94 = fadd float %88, %93
  %95 = add nuw nsw i64 %89, 1
  %exitcond36.not = icmp eq i64 %95, %10
  br i1 %exitcond36.not, label %.lr.ph20, label %87

96:                                               ; preds = %.lr.ph20, %96
  %97 = phi i64 [ 0, %.lr.ph20 ], [ %101, %96 ]
  %98 = getelementptr float, ptr %86, i64 %97
  %99 = load float, ptr %98, align 4
  %100 = fdiv float %99, %94
  store float %100, ptr %98, align 4
  %101 = add nuw nsw i64 %97, 1
  %exitcond37.not = icmp eq i64 %101, %10
  br i1 %exitcond37.not, label %.loopexit, label %96

.loopexit:                                        ; preds = %96, %51, %.lr.ph21
  %102 = add nuw nsw i64 %52, 1
  %exitcond38.not = icmp eq i64 %102, %3
  br i1 %exitcond38.not, label %.preheader.lr.ph, label %51

.preheader:                                       ; preds = %.preheader.lr.ph, %._crit_edge25
  %103 = phi i64 [ 0, %.preheader.lr.ph ], [ %119, %._crit_edge25 ]
  br i1 %50, label %.lr.ph24, label %._crit_edge25

.lr.ph24:                                         ; preds = %.preheader
  %104 = mul i64 %103, %43
  %105 = getelementptr float, ptr %39, i64 %104
  br label %106

106:                                              ; preds = %.lr.ph24, %106
  %107 = phi <2 x float> [ zeroinitializer, %.lr.ph24 ], [ %116, %106 ]
  %108 = phi i64 [ 0, %.lr.ph24 ], [ %117, %106 ]
  %109 = getelementptr float, ptr %105, i64 %108
  %110 = load float, ptr %109, align 4
  %111 = insertelement <2 x float> poison, float %110, i64 0
  %112 = shufflevector <2 x float> %111, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx8 = shl i64 %108, 3
  %113 = getelementptr i8, ptr %15, i64 %.idx8
  %114 = load <2 x float>, ptr %113, align 4
  %115 = fmul <2 x float> %114, %112
  %116 = fadd <2 x float> %107, %115
  %117 = add nuw nsw i64 %108, 1
  %exitcond39.not = icmp eq i64 %117, %10
  br i1 %exitcond39.not, label %._crit_edge25, label %106

._crit_edge25:                                    ; preds = %106, %.preheader
  %.lcssa = phi <2 x float> [ zeroinitializer, %.preheader ], [ %116, %106 ]
  %.idx = shl i64 %103, 3
  %118 = getelementptr i8, ptr %32, i64 %.idx
  store <2 x float> %.lcssa, ptr %118, align 4
  %119 = add nuw nsw i64 %103, 1
  %exitcond40.not = icmp eq i64 %119, %3
  br i1 %exitcond40.not, label %._crit_edge27, label %.preheader

._crit_edge27:                                    ; preds = %._crit_edge25, %45
  ret void
}

; Function Attrs: nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none)
define void @_mlir_ciface_table(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2, ptr nocapture readonly %3, ptr nocapture readonly %4, ptr nocapture readonly %5, ptr nocapture readonly %6) local_unnamed_addr #3 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt20 = getelementptr inbounds nuw i8, ptr %1, i64 24
  %.unpack21.unpack = load i64, ptr %.elt20, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %.elt46 = getelementptr inbounds nuw i8, ptr %3, i64 8
  %.unpack47 = load ptr, ptr %.elt46, align 8
  %.elt57 = getelementptr inbounds nuw i8, ptr %4, i64 8
  %.unpack58 = load ptr, ptr %.elt57, align 8
  %.elt68 = getelementptr inbounds nuw i8, ptr %5, i64 8
  %.unpack69 = load ptr, ptr %.elt68, align 8
  %.elt83 = getelementptr inbounds nuw i8, ptr %6, i64 8
  %.unpack84 = load ptr, ptr %.elt83, align 8
  %.elt89 = getelementptr inbounds nuw i8, ptr %6, i64 40
  %.unpack90.unpack = load i64, ptr %.elt89, align 8
  %8 = icmp sgt i64 %.unpack6.unpack, 0
  br i1 %8, label %.lr.ph23.i, label %table.exit

.lr.ph23.i:                                       ; preds = %7
  %9 = icmp sgt i64 %.unpack21.unpack, 0
  %10 = shl i64 %.unpack90.unpack, 2
  %11 = shl nuw i64 %.unpack21.unpack, 2
  br label %12

12:                                               ; preds = %.loopexit.i, %.lr.ph23.i
  %13 = phi i64 [ 0, %.lr.ph23.i ], [ %57, %.loopexit.i ]
  %14 = mul i64 %10, %13
  %scevgep.i = getelementptr i8, ptr %.unpack84, i64 %14
  %15 = getelementptr i32, ptr %.unpack58, i64 %13
  %16 = load i32, ptr %15, align 4
  %17 = sext i32 %16 to i64
  br i1 %9, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %12
  %18 = mul i64 %13, %.unpack90.unpack
  %19 = getelementptr float, ptr %.unpack84, i64 %18
  %.idx28.i = shl i64 %13, 4
  %invariant.gep.i = getelementptr i8, ptr %.unpack2, i64 %.idx28.i
  br label %20

20:                                               ; preds = %38, %.lr.ph.i
  %21 = phi float [ 0xFFF0000000000000, %.lr.ph.i ], [ %41, %38 ]
  %22 = phi i64 [ 0, %.lr.ph.i ], [ %42, %38 ]
  %23 = icmp ult i64 %22, %17
  %24 = getelementptr i8, ptr %.unpack47, i64 %22
  %25 = load i8, ptr %24, align 1
  %26 = icmp ne i8 %25, 0
  %27 = and i1 %23, %26
  br i1 %27, label %.preheader10.i, label %38

.preheader10.i:                                   ; preds = %20
  %.idx29.i = shl i64 %22, 4
  %invariant.gep47.i = getelementptr i8, ptr %.unpack17, i64 %.idx29.i
  br label %28

28:                                               ; preds = %28, %.preheader10.i
  %29 = phi float [ 0.000000e+00, %.preheader10.i ], [ %34, %28 ]
  %30 = phi i64 [ 0, %.preheader10.i ], [ %35, %28 ]
  %gep.i = getelementptr float, ptr %invariant.gep.i, i64 %30
  %31 = load float, ptr %gep.i, align 4
  %gep48.i = getelementptr float, ptr %invariant.gep47.i, i64 %30
  %32 = load float, ptr %gep48.i, align 4
  %33 = fmul float %31, %32
  %34 = fadd float %29, %33
  %35 = add nuw nsw i64 %30, 1
  %exitcond.not.i = icmp eq i64 %35, 4
  br i1 %exitcond.not.i, label %36, label %28

36:                                               ; preds = %28
  %37 = fmul float %34, 5.000000e-01
  br label %38

38:                                               ; preds = %36, %20
  %39 = phi float [ %37, %36 ], [ 0xFFF0000000000000, %20 ]
  %40 = getelementptr float, ptr %19, i64 %22
  store float %39, ptr %40, align 4
  %41 = tail call float @llvm.maxnum.f32(float %21, float %39)
  %42 = add nuw nsw i64 %22, 1
  %exitcond35.not.i = icmp eq i64 %42, %.unpack21.unpack
  br i1 %exitcond35.not.i, label %._crit_edge.i, label %20

._crit_edge.i:                                    ; preds = %38
  %43 = fcmp ueq float %41, 0xFFF0000000000000
  br i1 %43, label %.preheader11.i, label %.preheader14.i

.preheader11.i:                                   ; preds = %._crit_edge.i
  tail call void @llvm.memset.p0.i64(ptr align 4 %scevgep.i, i8 0, i64 %11, i1 false)
  br label %.loopexit.i

.preheader14.i:                                   ; preds = %._crit_edge.i, %.preheader14.i
  %44 = phi float [ %50, %.preheader14.i ], [ 0.000000e+00, %._crit_edge.i ]
  %45 = phi i64 [ %51, %.preheader14.i ], [ 0, %._crit_edge.i ]
  %46 = getelementptr float, ptr %19, i64 %45
  %47 = load float, ptr %46, align 4
  %48 = fsub float %47, %41
  %49 = tail call float @llvm.exp.f32(float %48)
  store float %49, ptr %46, align 4
  %50 = fadd float %44, %49
  %51 = add nuw nsw i64 %45, 1
  %exitcond36.not.i = icmp eq i64 %51, %.unpack21.unpack
  br i1 %exitcond36.not.i, label %.preheader12.i, label %.preheader14.i

.preheader12.i:                                   ; preds = %.preheader14.i, %.preheader12.i
  %52 = phi i64 [ %56, %.preheader12.i ], [ 0, %.preheader14.i ]
  %53 = getelementptr float, ptr %19, i64 %52
  %54 = load float, ptr %53, align 4
  %55 = fdiv float %54, %50
  store float %55, ptr %53, align 4
  %56 = add nuw nsw i64 %52, 1
  %exitcond37.not.i = icmp eq i64 %56, %.unpack21.unpack
  br i1 %exitcond37.not.i, label %.loopexit.i, label %.preheader12.i

.loopexit.i:                                      ; preds = %.preheader12.i, %.preheader11.i, %12
  %57 = add nuw nsw i64 %13, 1
  %exitcond38.not.i = icmp eq i64 %57, %.unpack6.unpack
  br i1 %exitcond38.not.i, label %.preheader.i, label %12

.preheader.i:                                     ; preds = %.loopexit.i, %._crit_edge25.i
  %58 = phi i64 [ %74, %._crit_edge25.i ], [ 0, %.loopexit.i ]
  br i1 %9, label %.lr.ph24.i, label %._crit_edge25.i

.lr.ph24.i:                                       ; preds = %.preheader.i
  %59 = mul i64 %58, %.unpack90.unpack
  %60 = getelementptr float, ptr %.unpack84, i64 %59
  br label %61

61:                                               ; preds = %61, %.lr.ph24.i
  %62 = phi <2 x float> [ zeroinitializer, %.lr.ph24.i ], [ %71, %61 ]
  %63 = phi i64 [ 0, %.lr.ph24.i ], [ %72, %61 ]
  %64 = getelementptr float, ptr %60, i64 %63
  %65 = load float, ptr %64, align 4
  %66 = insertelement <2 x float> poison, float %65, i64 0
  %67 = shufflevector <2 x float> %66, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx8.i = shl i64 %63, 3
  %68 = getelementptr i8, ptr %.unpack32, i64 %.idx8.i
  %69 = load <2 x float>, ptr %68, align 4
  %70 = fmul <2 x float> %69, %67
  %71 = fadd <2 x float> %62, %70
  %72 = add nuw nsw i64 %63, 1
  %exitcond39.not.i = icmp eq i64 %72, %.unpack21.unpack
  br i1 %exitcond39.not.i, label %._crit_edge25.i, label %61

._crit_edge25.i:                                  ; preds = %61, %.preheader.i
  %.lcssa.i = phi <2 x float> [ zeroinitializer, %.preheader.i ], [ %71, %61 ]
  %.idx.i = shl i64 %58, 3
  %73 = getelementptr i8, ptr %.unpack69, i64 %.idx.i
  store <2 x float> %.lcssa.i, ptr %73, align 4
  %74 = add nuw nsw i64 %58, 1
  %exitcond40.not.i = icmp eq i64 %74, %.unpack6.unpack
  br i1 %exitcond40.not.i, label %table.exit, label %.preheader.i

table.exit:                                       ; preds = %._crit_edge25.i, %7
  ret void
}

; Function Attrs: nounwind
define void @full(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture readonly %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr nocapture readnone %21, ptr nocapture readonly %22, i64 %23, i64 %24, i64 %25, ptr nocapture readnone %26, ptr nocapture readonly %27, i64 %28, i64 %29, i64 %30, ptr nocapture readnone %31, ptr nocapture writeonly %32, i64 %33, i64 %34, i64 %35, i64 %36, i64 %37) local_unnamed_addr #4 {
  %39 = shl i64 %3, 2
  %.idx = mul i64 %39, %10
  %40 = tail call ptr @malloc(i64 %.idx)
  %41 = icmp sgt i64 %3, 0
  br i1 %41, label %.lr.ph24, label %._crit_edge28

.lr.ph24:                                         ; preds = %38
  %42 = icmp sgt i64 %10, 0
  %43 = shl i64 %10, 2
  br label %45

.preheader.lr.ph:                                 ; preds = %.loopexit
  %44 = icmp sgt i64 %10, 0
  br label %.preheader

45:                                               ; preds = %.lr.ph24, %.loopexit
  %46 = phi i64 [ 0, %.lr.ph24 ], [ %96, %.loopexit ]
  %47 = mul i64 %43, %46
  %scevgep = getelementptr i8, ptr %40, i64 %47
  %48 = getelementptr i32, ptr %27, i64 %46
  %49 = load i32, ptr %48, align 4
  %50 = sext i32 %49 to i64
  br i1 %42, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %45
  %51 = mul i64 %46, %10
  %52 = getelementptr float, ptr %40, i64 %51
  %.idx29 = shl i64 %46, 4
  %invariant.gep = getelementptr i8, ptr %1, i64 %.idx29
  br label %53

53:                                               ; preds = %.lr.ph, %71
  %54 = phi float [ 0xFFF0000000000000, %.lr.ph ], [ %74, %71 ]
  %55 = phi i64 [ 0, %.lr.ph ], [ %75, %71 ]
  %56 = icmp ult i64 %55, %50
  %57 = getelementptr i8, ptr %22, i64 %55
  %58 = load i8, ptr %57, align 1
  %59 = icmp ne i8 %58, 0
  %60 = and i1 %56, %59
  br i1 %60, label %.preheader11, label %71

.preheader11:                                     ; preds = %53
  %.idx30 = shl i64 %55, 4
  %invariant.gep48 = getelementptr i8, ptr %8, i64 %.idx30
  br label %61

61:                                               ; preds = %.preheader11, %61
  %62 = phi float [ 0.000000e+00, %.preheader11 ], [ %67, %61 ]
  %63 = phi i64 [ 0, %.preheader11 ], [ %68, %61 ]
  %gep = getelementptr float, ptr %invariant.gep, i64 %63
  %64 = load float, ptr %gep, align 4
  %gep49 = getelementptr float, ptr %invariant.gep48, i64 %63
  %65 = load float, ptr %gep49, align 4
  %66 = fmul float %64, %65
  %67 = fadd float %62, %66
  %68 = add nuw nsw i64 %63, 1
  %exitcond.not = icmp eq i64 %68, 4
  br i1 %exitcond.not, label %69, label %61

69:                                               ; preds = %61
  %70 = fmul float %67, 5.000000e-01
  br label %71

71:                                               ; preds = %69, %53
  %72 = phi float [ %70, %69 ], [ 0xFFF0000000000000, %53 ]
  %73 = getelementptr float, ptr %52, i64 %55
  store float %72, ptr %73, align 4
  %74 = tail call float @llvm.maxnum.f32(float %54, float %72)
  %75 = add nuw nsw i64 %55, 1
  %exitcond36.not = icmp eq i64 %75, %10
  br i1 %exitcond36.not, label %._crit_edge, label %53

._crit_edge:                                      ; preds = %71
  %76 = fcmp ueq float %74, 0xFFF0000000000000
  br i1 %76, label %.lr.ph22, label %.lr.ph19

.lr.ph19:                                         ; preds = %._crit_edge
  %77 = mul i64 %46, %10
  %78 = getelementptr float, ptr %40, i64 %77
  br label %81

.lr.ph22:                                         ; preds = %._crit_edge
  tail call void @llvm.memset.p0.i64(ptr align 4 %scevgep, i8 0, i64 %43, i1 false)
  br label %.loopexit

.lr.ph21:                                         ; preds = %81
  %79 = mul i64 %46, %10
  %80 = getelementptr float, ptr %40, i64 %79
  br label %90

81:                                               ; preds = %.lr.ph19, %81
  %82 = phi float [ 0.000000e+00, %.lr.ph19 ], [ %88, %81 ]
  %83 = phi i64 [ 0, %.lr.ph19 ], [ %89, %81 ]
  %84 = getelementptr float, ptr %78, i64 %83
  %85 = load float, ptr %84, align 4
  %86 = fsub float %85, %74
  %87 = tail call float @llvm.exp.f32(float %86)
  store float %87, ptr %84, align 4
  %88 = fadd float %82, %87
  %89 = add nuw nsw i64 %83, 1
  %exitcond37.not = icmp eq i64 %89, %10
  br i1 %exitcond37.not, label %.lr.ph21, label %81

90:                                               ; preds = %.lr.ph21, %90
  %91 = phi i64 [ 0, %.lr.ph21 ], [ %95, %90 ]
  %92 = getelementptr float, ptr %80, i64 %91
  %93 = load float, ptr %92, align 4
  %94 = fdiv float %93, %88
  store float %94, ptr %92, align 4
  %95 = add nuw nsw i64 %91, 1
  %exitcond38.not = icmp eq i64 %95, %10
  br i1 %exitcond38.not, label %.loopexit, label %90

.loopexit:                                        ; preds = %90, %45, %.lr.ph22
  %96 = add nuw nsw i64 %46, 1
  %exitcond39.not = icmp eq i64 %96, %3
  br i1 %exitcond39.not, label %.preheader.lr.ph, label %45

.preheader:                                       ; preds = %.preheader.lr.ph, %._crit_edge26
  %97 = phi i64 [ 0, %.preheader.lr.ph ], [ %113, %._crit_edge26 ]
  br i1 %44, label %.lr.ph25, label %._crit_edge26

.lr.ph25:                                         ; preds = %.preheader
  %98 = mul i64 %97, %10
  %99 = getelementptr float, ptr %40, i64 %98
  br label %100

100:                                              ; preds = %.lr.ph25, %100
  %101 = phi <2 x float> [ zeroinitializer, %.lr.ph25 ], [ %110, %100 ]
  %102 = phi i64 [ 0, %.lr.ph25 ], [ %111, %100 ]
  %103 = getelementptr float, ptr %99, i64 %102
  %104 = load float, ptr %103, align 4
  %105 = insertelement <2 x float> poison, float %104, i64 0
  %106 = shufflevector <2 x float> %105, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx9 = shl i64 %102, 3
  %107 = getelementptr i8, ptr %15, i64 %.idx9
  %108 = load <2 x float>, ptr %107, align 4
  %109 = fmul <2 x float> %108, %106
  %110 = fadd <2 x float> %101, %109
  %111 = add nuw nsw i64 %102, 1
  %exitcond40.not = icmp eq i64 %111, %10
  br i1 %exitcond40.not, label %._crit_edge26, label %100

._crit_edge26:                                    ; preds = %100, %.preheader
  %.lcssa = phi <2 x float> [ zeroinitializer, %.preheader ], [ %110, %100 ]
  %.idx8 = shl i64 %97, 3
  %112 = getelementptr i8, ptr %32, i64 %.idx8
  store <2 x float> %.lcssa, ptr %112, align 4
  %113 = add nuw nsw i64 %97, 1
  %exitcond41.not = icmp eq i64 %113, %3
  br i1 %exitcond41.not, label %._crit_edge28, label %.preheader

._crit_edge28:                                    ; preds = %._crit_edge26, %38
  tail call void @free(ptr %40)
  ret void
}

; Function Attrs: nounwind
define void @_mlir_ciface_full(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2, ptr nocapture readonly %3, ptr nocapture readonly %4, ptr nocapture readonly %5) local_unnamed_addr #4 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt20 = getelementptr inbounds nuw i8, ptr %1, i64 24
  %.unpack21.unpack = load i64, ptr %.elt20, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %.elt46 = getelementptr inbounds nuw i8, ptr %3, i64 8
  %.unpack47 = load ptr, ptr %.elt46, align 8
  %.elt57 = getelementptr inbounds nuw i8, ptr %4, i64 8
  %.unpack58 = load ptr, ptr %.elt57, align 8
  %.elt68 = getelementptr inbounds nuw i8, ptr %5, i64 8
  %.unpack69 = load ptr, ptr %.elt68, align 8
  %7 = shl i64 %.unpack6.unpack, 2
  %.idx.i = mul i64 %7, %.unpack21.unpack
  %8 = tail call ptr @malloc(i64 %.idx.i)
  %9 = icmp sgt i64 %.unpack6.unpack, 0
  br i1 %9, label %.lr.ph24.i, label %full.exit

.lr.ph24.i:                                       ; preds = %6
  %10 = icmp sgt i64 %.unpack21.unpack, 0
  %11 = shl i64 %.unpack21.unpack, 2
  br label %12

12:                                               ; preds = %.loopexit.i, %.lr.ph24.i
  %13 = phi i64 [ 0, %.lr.ph24.i ], [ %57, %.loopexit.i ]
  %14 = mul i64 %13, %11
  %scevgep.i = getelementptr i8, ptr %8, i64 %14
  %15 = getelementptr i32, ptr %.unpack58, i64 %13
  %16 = load i32, ptr %15, align 4
  %17 = sext i32 %16 to i64
  br i1 %10, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %12
  %18 = mul i64 %13, %.unpack21.unpack
  %19 = getelementptr float, ptr %8, i64 %18
  %.idx29.i = shl i64 %13, 4
  %invariant.gep.i = getelementptr i8, ptr %.unpack2, i64 %.idx29.i
  br label %20

20:                                               ; preds = %38, %.lr.ph.i
  %21 = phi float [ 0xFFF0000000000000, %.lr.ph.i ], [ %41, %38 ]
  %22 = phi i64 [ 0, %.lr.ph.i ], [ %42, %38 ]
  %23 = icmp ult i64 %22, %17
  %24 = getelementptr i8, ptr %.unpack47, i64 %22
  %25 = load i8, ptr %24, align 1
  %26 = icmp ne i8 %25, 0
  %27 = and i1 %23, %26
  br i1 %27, label %.preheader11.i, label %38

.preheader11.i:                                   ; preds = %20
  %.idx30.i = shl i64 %22, 4
  %invariant.gep48.i = getelementptr i8, ptr %.unpack17, i64 %.idx30.i
  br label %28

28:                                               ; preds = %28, %.preheader11.i
  %29 = phi float [ 0.000000e+00, %.preheader11.i ], [ %34, %28 ]
  %30 = phi i64 [ 0, %.preheader11.i ], [ %35, %28 ]
  %gep.i = getelementptr float, ptr %invariant.gep.i, i64 %30
  %31 = load float, ptr %gep.i, align 4
  %gep49.i = getelementptr float, ptr %invariant.gep48.i, i64 %30
  %32 = load float, ptr %gep49.i, align 4
  %33 = fmul float %31, %32
  %34 = fadd float %29, %33
  %35 = add nuw nsw i64 %30, 1
  %exitcond.not.i = icmp eq i64 %35, 4
  br i1 %exitcond.not.i, label %36, label %28

36:                                               ; preds = %28
  %37 = fmul float %34, 5.000000e-01
  br label %38

38:                                               ; preds = %36, %20
  %39 = phi float [ %37, %36 ], [ 0xFFF0000000000000, %20 ]
  %40 = getelementptr float, ptr %19, i64 %22
  store float %39, ptr %40, align 4
  %41 = tail call float @llvm.maxnum.f32(float %21, float %39)
  %42 = add nuw nsw i64 %22, 1
  %exitcond36.not.i = icmp eq i64 %42, %.unpack21.unpack
  br i1 %exitcond36.not.i, label %._crit_edge.i, label %20

._crit_edge.i:                                    ; preds = %38
  %43 = fcmp ueq float %41, 0xFFF0000000000000
  br i1 %43, label %.preheader12.i, label %.preheader15.i

.preheader12.i:                                   ; preds = %._crit_edge.i
  tail call void @llvm.memset.p0.i64(ptr align 4 %scevgep.i, i8 0, i64 %11, i1 false)
  br label %.loopexit.i

.preheader15.i:                                   ; preds = %._crit_edge.i, %.preheader15.i
  %44 = phi float [ %50, %.preheader15.i ], [ 0.000000e+00, %._crit_edge.i ]
  %45 = phi i64 [ %51, %.preheader15.i ], [ 0, %._crit_edge.i ]
  %46 = getelementptr float, ptr %19, i64 %45
  %47 = load float, ptr %46, align 4
  %48 = fsub float %47, %41
  %49 = tail call float @llvm.exp.f32(float %48)
  store float %49, ptr %46, align 4
  %50 = fadd float %44, %49
  %51 = add nuw nsw i64 %45, 1
  %exitcond37.not.i = icmp eq i64 %51, %.unpack21.unpack
  br i1 %exitcond37.not.i, label %.preheader13.i, label %.preheader15.i

.preheader13.i:                                   ; preds = %.preheader15.i, %.preheader13.i
  %52 = phi i64 [ %56, %.preheader13.i ], [ 0, %.preheader15.i ]
  %53 = getelementptr float, ptr %19, i64 %52
  %54 = load float, ptr %53, align 4
  %55 = fdiv float %54, %50
  store float %55, ptr %53, align 4
  %56 = add nuw nsw i64 %52, 1
  %exitcond38.not.i = icmp eq i64 %56, %.unpack21.unpack
  br i1 %exitcond38.not.i, label %.loopexit.i, label %.preheader13.i

.loopexit.i:                                      ; preds = %.preheader13.i, %.preheader12.i, %12
  %57 = add nuw nsw i64 %13, 1
  %exitcond39.not.i = icmp eq i64 %57, %.unpack6.unpack
  br i1 %exitcond39.not.i, label %.preheader.i, label %12

.preheader.i:                                     ; preds = %.loopexit.i, %._crit_edge26.i
  %58 = phi i64 [ %74, %._crit_edge26.i ], [ 0, %.loopexit.i ]
  br i1 %10, label %.lr.ph25.i, label %._crit_edge26.i

.lr.ph25.i:                                       ; preds = %.preheader.i
  %59 = mul i64 %58, %.unpack21.unpack
  %60 = getelementptr float, ptr %8, i64 %59
  br label %61

61:                                               ; preds = %61, %.lr.ph25.i
  %62 = phi <2 x float> [ zeroinitializer, %.lr.ph25.i ], [ %71, %61 ]
  %63 = phi i64 [ 0, %.lr.ph25.i ], [ %72, %61 ]
  %64 = getelementptr float, ptr %60, i64 %63
  %65 = load float, ptr %64, align 4
  %66 = insertelement <2 x float> poison, float %65, i64 0
  %67 = shufflevector <2 x float> %66, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx9.i = shl i64 %63, 3
  %68 = getelementptr i8, ptr %.unpack32, i64 %.idx9.i
  %69 = load <2 x float>, ptr %68, align 4
  %70 = fmul <2 x float> %69, %67
  %71 = fadd <2 x float> %62, %70
  %72 = add nuw nsw i64 %63, 1
  %exitcond40.not.i = icmp eq i64 %72, %.unpack21.unpack
  br i1 %exitcond40.not.i, label %._crit_edge26.i, label %61

._crit_edge26.i:                                  ; preds = %61, %.preheader.i
  %.lcssa.i = phi <2 x float> [ zeroinitializer, %.preheader.i ], [ %71, %61 ]
  %.idx8.i = shl i64 %58, 3
  %73 = getelementptr i8, ptr %.unpack69, i64 %.idx8.i
  store <2 x float> %.lcssa.i, ptr %73, align 4
  %74 = add nuw nsw i64 %58, 1
  %exitcond41.not.i = icmp eq i64 %74, %.unpack6.unpack
  br i1 %exitcond41.not.i, label %full.exit, label %.preheader.i

full.exit:                                        ; preds = %._crit_edge26.i, %6
  tail call void @free(ptr %8)
  ret void
}

; Function Attrs: nounwind
define void @stream(ptr nocapture readnone %0, ptr nocapture readonly %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr nocapture readnone %7, ptr nocapture readonly %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr nocapture readnone %14, ptr nocapture readonly %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr nocapture readnone %21, ptr nocapture readonly %22, i64 %23, i64 %24, i64 %25, ptr nocapture readnone %26, ptr nocapture readonly %27, i64 %28, i64 %29, i64 %30, ptr nocapture readnone %31, ptr nocapture writeonly %32, i64 %33, i64 %34, i64 %35, i64 %36, i64 %37, i64 %38) local_unnamed_addr #4 {
  %.idx = shl i64 %38, 2
  %40 = tail call ptr @malloc(i64 %.idx)
  %41 = icmp sgt i64 %3, 0
  br i1 %41, label %.preheader9.lr.ph, label %._crit_edge23

.preheader9.lr.ph:                                ; preds = %39
  %42 = icmp sgt i64 %10, 0
  br label %.preheader9

.preheader9:                                      ; preds = %.preheader9.lr.ph, %._crit_edge20
  %43 = phi i64 [ 0, %.preheader9.lr.ph ], [ %113, %._crit_edge20 ]
  br i1 %42, label %.lr.ph19, label %._crit_edge20

.lr.ph19:                                         ; preds = %.preheader9
  %44 = getelementptr i32, ptr %27, i64 %43
  %45 = load i32, ptr %44, align 4
  %46 = sext i32 %45 to i64
  %.idx24 = shl i64 %43, 4
  %invariant.gep = getelementptr i8, ptr %1, i64 %.idx24
  br label %47

47:                                               ; preds = %.lr.ph19, %.loopexit
  %indvars.iv = phi i64 [ %38, %.lr.ph19 ], [ %indvars.iv.next, %.loopexit ]
  %48 = phi <2 x float> [ zeroinitializer, %.lr.ph19 ], [ %105, %.loopexit ]
  %49 = phi float [ 0.000000e+00, %.lr.ph19 ], [ %104, %.loopexit ]
  %50 = phi float [ 0xFFF0000000000000, %.lr.ph19 ], [ %103, %.loopexit ]
  %51 = phi i64 [ 0, %.lr.ph19 ], [ %52, %.loopexit ]
  %umin32 = tail call i64 @llvm.umin.i64(i64 %10, i64 %indvars.iv)
  %52 = add i64 %51, %38
  %53 = tail call i64 @llvm.umin.i64(i64 %52, i64 %10)
  %54 = icmp slt i64 %51, %53
  br i1 %54, label %.lr.ph, label %.loopexit

.lr.ph:                                           ; preds = %47, %72
  %55 = phi float [ %76, %72 ], [ 0xFFF0000000000000, %47 ]
  %56 = phi i64 [ %77, %72 ], [ %51, %47 ]
  %57 = icmp ult i64 %56, %46
  %58 = getelementptr i8, ptr %22, i64 %56
  %59 = load i8, ptr %58, align 1
  %60 = icmp ne i8 %59, 0
  %61 = and i1 %57, %60
  br i1 %61, label %.preheader, label %72

.preheader:                                       ; preds = %.lr.ph
  %.idx25 = shl i64 %56, 4
  %invariant.gep41 = getelementptr i8, ptr %8, i64 %.idx25
  br label %62

62:                                               ; preds = %.preheader, %62
  %63 = phi float [ 0.000000e+00, %.preheader ], [ %68, %62 ]
  %64 = phi i64 [ 0, %.preheader ], [ %69, %62 ]
  %gep = getelementptr float, ptr %invariant.gep, i64 %64
  %65 = load float, ptr %gep, align 4
  %gep42 = getelementptr float, ptr %invariant.gep41, i64 %64
  %66 = load float, ptr %gep42, align 4
  %67 = fmul float %65, %66
  %68 = fadd float %63, %67
  %69 = add nuw nsw i64 %64, 1
  %exitcond.not = icmp eq i64 %69, 4
  br i1 %exitcond.not, label %70, label %62

70:                                               ; preds = %62
  %71 = fmul float %68, 5.000000e-01
  br label %72

72:                                               ; preds = %70, %.lr.ph
  %73 = phi float [ %71, %70 ], [ 0xFFF0000000000000, %.lr.ph ]
  %74 = sub i64 %56, %51
  %75 = getelementptr float, ptr %40, i64 %74
  store float %73, ptr %75, align 4
  %76 = tail call float @llvm.maxnum.f32(float %55, float %73)
  %77 = add nsw i64 %56, 1
  %exitcond31.not = icmp eq i64 %77, %umin32
  br i1 %exitcond31.not, label %._crit_edge, label %.lr.ph

._crit_edge:                                      ; preds = %72
  %78 = fcmp ueq float %76, 0xFFF0000000000000
  br i1 %78, label %.loopexit, label %79

79:                                               ; preds = %._crit_edge
  %80 = tail call float @llvm.maxnum.f32(float %50, float %76)
  %81 = fsub float %50, %80
  %82 = tail call float @llvm.exp.f32(float %81)
  %83 = insertelement <2 x float> poison, float %82, i64 0
  %84 = shufflevector <2 x float> %83, <2 x float> poison, <2 x i32> zeroinitializer
  %85 = fmul float %49, %82
  %86 = fmul <2 x float> %48, %84
  br label %.lr.ph16

.lr.ph16:                                         ; preds = %79, %.lr.ph16
  %87 = phi <2 x float> [ %100, %.lr.ph16 ], [ %86, %79 ]
  %88 = phi float [ %101, %.lr.ph16 ], [ %85, %79 ]
  %89 = phi i64 [ %102, %.lr.ph16 ], [ %51, %79 ]
  %90 = sub i64 %89, %51
  %91 = getelementptr float, ptr %40, i64 %90
  %92 = load float, ptr %91, align 4
  %93 = fsub float %92, %80
  %94 = tail call float @llvm.exp.f32(float %93)
  %95 = insertelement <2 x float> poison, float %94, i64 0
  %96 = shufflevector <2 x float> %95, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx8 = shl i64 %89, 3
  %97 = getelementptr i8, ptr %15, i64 %.idx8
  %98 = load <2 x float>, ptr %97, align 4
  %99 = fmul <2 x float> %98, %96
  %100 = fadd <2 x float> %87, %99
  %101 = fadd float %88, %94
  %102 = add nsw i64 %89, 1
  %exitcond33.not = icmp eq i64 %102, %umin32
  br i1 %exitcond33.not, label %.loopexit, label %.lr.ph16

.loopexit:                                        ; preds = %.lr.ph16, %47, %._crit_edge
  %103 = phi float [ %50, %._crit_edge ], [ %50, %47 ], [ %80, %.lr.ph16 ]
  %104 = phi float [ %49, %._crit_edge ], [ %49, %47 ], [ %101, %.lr.ph16 ]
  %105 = phi <2 x float> [ %48, %._crit_edge ], [ %48, %47 ], [ %100, %.lr.ph16 ]
  %106 = icmp slt i64 %52, %10
  %indvars.iv.next = add i64 %indvars.iv, %38
  br i1 %106, label %47, label %._crit_edge20

._crit_edge20:                                    ; preds = %.loopexit, %.preheader9
  %.lcssa14 = phi float [ 0.000000e+00, %.preheader9 ], [ %104, %.loopexit ]
  %.lcssa13 = phi <2 x float> [ zeroinitializer, %.preheader9 ], [ %105, %.loopexit ]
  %107 = fcmp ogt float %.lcssa14, 0.000000e+00
  %108 = insertelement <2 x float> poison, float %.lcssa14, i64 0
  %109 = shufflevector <2 x float> %108, <2 x float> poison, <2 x i32> zeroinitializer
  %110 = fdiv <2 x float> %.lcssa13, %109
  %111 = select i1 %107, <2 x float> %110, <2 x float> zeroinitializer
  %.idx7 = shl i64 %43, 3
  %112 = getelementptr i8, ptr %32, i64 %.idx7
  store <2 x float> %111, ptr %112, align 4
  %113 = add nuw nsw i64 %43, 1
  %exitcond34.not = icmp eq i64 %113, %3
  br i1 %exitcond34.not, label %._crit_edge23, label %.preheader9

._crit_edge23:                                    ; preds = %._crit_edge20, %39
  tail call void @free(ptr %40)
  ret void
}

; Function Attrs: nounwind
define void @_mlir_ciface_stream(ptr nocapture readonly %0, ptr nocapture readonly %1, ptr nocapture readonly %2, ptr nocapture readonly %3, ptr nocapture readonly %4, ptr nocapture readonly %5, i64 %6) local_unnamed_addr #4 {
  %.elt1 = getelementptr inbounds nuw i8, ptr %0, i64 8
  %.unpack2 = load ptr, ptr %.elt1, align 8
  %.elt5 = getelementptr inbounds nuw i8, ptr %0, i64 24
  %.unpack6.unpack = load i64, ptr %.elt5, align 8
  %.elt16 = getelementptr inbounds nuw i8, ptr %1, i64 8
  %.unpack17 = load ptr, ptr %.elt16, align 8
  %.elt20 = getelementptr inbounds nuw i8, ptr %1, i64 24
  %.unpack21.unpack = load i64, ptr %.elt20, align 8
  %.elt31 = getelementptr inbounds nuw i8, ptr %2, i64 8
  %.unpack32 = load ptr, ptr %.elt31, align 8
  %.elt46 = getelementptr inbounds nuw i8, ptr %3, i64 8
  %.unpack47 = load ptr, ptr %.elt46, align 8
  %.elt57 = getelementptr inbounds nuw i8, ptr %4, i64 8
  %.unpack58 = load ptr, ptr %.elt57, align 8
  %.elt68 = getelementptr inbounds nuw i8, ptr %5, i64 8
  %.unpack69 = load ptr, ptr %.elt68, align 8
  %.idx.i = shl i64 %6, 2
  %8 = tail call ptr @malloc(i64 %.idx.i)
  %9 = icmp sgt i64 %.unpack6.unpack, 0
  br i1 %9, label %.preheader9.lr.ph.i, label %stream.exit

.preheader9.lr.ph.i:                              ; preds = %7
  %10 = icmp sgt i64 %.unpack21.unpack, 0
  br label %.preheader9.i

.preheader9.i:                                    ; preds = %._crit_edge20.i, %.preheader9.lr.ph.i
  %11 = phi i64 [ 0, %.preheader9.lr.ph.i ], [ %81, %._crit_edge20.i ]
  br i1 %10, label %.lr.ph19.i, label %._crit_edge20.i

.lr.ph19.i:                                       ; preds = %.preheader9.i
  %12 = getelementptr i32, ptr %.unpack58, i64 %11
  %13 = load i32, ptr %12, align 4
  %14 = sext i32 %13 to i64
  %.idx24.i = shl i64 %11, 4
  %invariant.gep.i = getelementptr i8, ptr %.unpack2, i64 %.idx24.i
  br label %15

15:                                               ; preds = %.loopexit.i, %.lr.ph19.i
  %indvars.iv.i = phi i64 [ %6, %.lr.ph19.i ], [ %indvars.iv.next.i, %.loopexit.i ]
  %16 = phi <2 x float> [ zeroinitializer, %.lr.ph19.i ], [ %73, %.loopexit.i ]
  %17 = phi float [ 0.000000e+00, %.lr.ph19.i ], [ %72, %.loopexit.i ]
  %18 = phi float [ 0xFFF0000000000000, %.lr.ph19.i ], [ %71, %.loopexit.i ]
  %19 = phi i64 [ 0, %.lr.ph19.i ], [ %20, %.loopexit.i ]
  %umin32.i = tail call i64 @llvm.umin.i64(i64 %.unpack21.unpack, i64 %indvars.iv.i)
  %20 = add i64 %19, %6
  %21 = tail call i64 @llvm.umin.i64(i64 %20, i64 %.unpack21.unpack)
  %22 = icmp slt i64 %19, %21
  br i1 %22, label %.lr.ph.i, label %.loopexit.i

.lr.ph.i:                                         ; preds = %15, %40
  %23 = phi float [ %44, %40 ], [ 0xFFF0000000000000, %15 ]
  %24 = phi i64 [ %45, %40 ], [ %19, %15 ]
  %25 = icmp ult i64 %24, %14
  %26 = getelementptr i8, ptr %.unpack47, i64 %24
  %27 = load i8, ptr %26, align 1
  %28 = icmp ne i8 %27, 0
  %29 = and i1 %25, %28
  br i1 %29, label %.preheader.i, label %40

.preheader.i:                                     ; preds = %.lr.ph.i
  %.idx25.i = shl i64 %24, 4
  %invariant.gep41.i = getelementptr i8, ptr %.unpack17, i64 %.idx25.i
  br label %30

30:                                               ; preds = %30, %.preheader.i
  %31 = phi float [ 0.000000e+00, %.preheader.i ], [ %36, %30 ]
  %32 = phi i64 [ 0, %.preheader.i ], [ %37, %30 ]
  %gep.i = getelementptr float, ptr %invariant.gep.i, i64 %32
  %33 = load float, ptr %gep.i, align 4
  %gep42.i = getelementptr float, ptr %invariant.gep41.i, i64 %32
  %34 = load float, ptr %gep42.i, align 4
  %35 = fmul float %33, %34
  %36 = fadd float %31, %35
  %37 = add nuw nsw i64 %32, 1
  %exitcond.not.i = icmp eq i64 %37, 4
  br i1 %exitcond.not.i, label %38, label %30

38:                                               ; preds = %30
  %39 = fmul float %36, 5.000000e-01
  br label %40

40:                                               ; preds = %38, %.lr.ph.i
  %41 = phi float [ %39, %38 ], [ 0xFFF0000000000000, %.lr.ph.i ]
  %42 = sub i64 %24, %19
  %43 = getelementptr float, ptr %8, i64 %42
  store float %41, ptr %43, align 4
  %44 = tail call float @llvm.maxnum.f32(float %23, float %41)
  %45 = add nsw i64 %24, 1
  %exitcond31.not.i = icmp eq i64 %45, %umin32.i
  br i1 %exitcond31.not.i, label %._crit_edge.i, label %.lr.ph.i

._crit_edge.i:                                    ; preds = %40
  %46 = fcmp ueq float %44, 0xFFF0000000000000
  br i1 %46, label %.loopexit.i, label %47

47:                                               ; preds = %._crit_edge.i
  %48 = tail call float @llvm.maxnum.f32(float %18, float %44)
  %49 = fsub float %18, %48
  %50 = tail call float @llvm.exp.f32(float %49)
  %51 = insertelement <2 x float> poison, float %50, i64 0
  %52 = shufflevector <2 x float> %51, <2 x float> poison, <2 x i32> zeroinitializer
  %53 = fmul float %17, %50
  %54 = fmul <2 x float> %16, %52
  br label %.lr.ph16.i

.lr.ph16.i:                                       ; preds = %.lr.ph16.i, %47
  %55 = phi <2 x float> [ %68, %.lr.ph16.i ], [ %54, %47 ]
  %56 = phi float [ %69, %.lr.ph16.i ], [ %53, %47 ]
  %57 = phi i64 [ %70, %.lr.ph16.i ], [ %19, %47 ]
  %58 = sub i64 %57, %19
  %59 = getelementptr float, ptr %8, i64 %58
  %60 = load float, ptr %59, align 4
  %61 = fsub float %60, %48
  %62 = tail call float @llvm.exp.f32(float %61)
  %63 = insertelement <2 x float> poison, float %62, i64 0
  %64 = shufflevector <2 x float> %63, <2 x float> poison, <2 x i32> zeroinitializer
  %.idx8.i = shl i64 %57, 3
  %65 = getelementptr i8, ptr %.unpack32, i64 %.idx8.i
  %66 = load <2 x float>, ptr %65, align 4
  %67 = fmul <2 x float> %66, %64
  %68 = fadd <2 x float> %55, %67
  %69 = fadd float %56, %62
  %70 = add nsw i64 %57, 1
  %exitcond33.not.i = icmp eq i64 %70, %umin32.i
  br i1 %exitcond33.not.i, label %.loopexit.i, label %.lr.ph16.i

.loopexit.i:                                      ; preds = %.lr.ph16.i, %._crit_edge.i, %15
  %71 = phi float [ %18, %._crit_edge.i ], [ %18, %15 ], [ %48, %.lr.ph16.i ]
  %72 = phi float [ %17, %._crit_edge.i ], [ %17, %15 ], [ %69, %.lr.ph16.i ]
  %73 = phi <2 x float> [ %16, %._crit_edge.i ], [ %16, %15 ], [ %68, %.lr.ph16.i ]
  %74 = icmp slt i64 %20, %.unpack21.unpack
  %indvars.iv.next.i = add i64 %indvars.iv.i, %6
  br i1 %74, label %15, label %._crit_edge20.i

._crit_edge20.i:                                  ; preds = %.loopexit.i, %.preheader9.i
  %.lcssa14.i = phi float [ 0.000000e+00, %.preheader9.i ], [ %72, %.loopexit.i ]
  %.lcssa13.i = phi <2 x float> [ zeroinitializer, %.preheader9.i ], [ %73, %.loopexit.i ]
  %75 = fcmp ogt float %.lcssa14.i, 0.000000e+00
  %76 = insertelement <2 x float> poison, float %.lcssa14.i, i64 0
  %77 = shufflevector <2 x float> %76, <2 x float> poison, <2 x i32> zeroinitializer
  %78 = fdiv <2 x float> %.lcssa13.i, %77
  %79 = select i1 %75, <2 x float> %78, <2 x float> zeroinitializer
  %.idx7.i = shl i64 %11, 3
  %80 = getelementptr i8, ptr %.unpack69, i64 %.idx7.i
  store <2 x float> %79, ptr %80, align 4
  %81 = add nuw nsw i64 %11, 1
  %exitcond34.not.i = icmp eq i64 %81, %.unpack6.unpack
  br i1 %exitcond34.not.i, label %stream.exit, label %.preheader9.i

stream.exit:                                      ; preds = %._crit_edge20.i, %7
  tail call void @free(ptr %8)
  ret void
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.exp.f32(float) #5

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.maxnum.f32(float, float) #5

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.umin.i64(i64, i64) #5

; Function Attrs: nocallback nofree nounwind willreturn memory(argmem: write)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #6

attributes #0 = { mustprogress nounwind willreturn allockind("free") memory(argmem: readwrite, inaccessiblemem: readwrite) "alloc-family"="malloc" "target-cpu"="x86-64" }
attributes #1 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(0) memory(inaccessiblemem: readwrite) "alloc-family"="malloc" "target-cpu"="x86-64" }
attributes #2 = { nofree norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="x86-64" }
attributes #3 = { nofree norecurse nosync nounwind memory(readwrite, inaccessiblemem: none) "target-cpu"="x86-64" }
attributes #4 = { nounwind "target-cpu"="x86-64" }
attributes #5 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) "target-cpu"="x86-64" }
attributes #6 = { nocallback nofree nounwind willreturn memory(argmem: write) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
