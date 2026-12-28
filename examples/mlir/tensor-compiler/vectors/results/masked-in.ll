; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define void @elementwise(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, ptr %5, ptr %6, i64 %7, i64 %8, i64 %9) {
  %11 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %5, 0
  %12 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %11, ptr %6, 1
  %13 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %12, i64 %7, 2
  %14 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %13, i64 %8, 3, 0
  %15 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %14, i64 %9, 4, 0
  %16 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %0, 0
  %17 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %16, ptr %1, 1
  %18 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 3, 0
  br label %22

22:                                               ; preds = %25, %10
  %23 = phi i64 [ %74, %25 ], [ 0, %10 ]
  %24 = icmp slt i64 %23, %21
  br i1 %24, label %25, label %75

25:                                               ; preds = %22
  %26 = mul nsw i64 %23, -1
  %27 = add i64 %26, %21
  %28 = call i64 @llvm.smin.i64(i64 %27, i64 4)
  %29 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 0
  %30 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 1
  %31 = insertvalue { ptr, ptr, i64 } undef, ptr %29, 0
  %32 = insertvalue { ptr, ptr, i64 } %31, ptr %30, 1
  %33 = insertvalue { ptr, ptr, i64 } %32, i64 0, 2
  %34 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 2
  %35 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 3, 0
  %36 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 4, 0
  %37 = extractvalue { ptr, ptr, i64 } %33, 0
  %38 = extractvalue { ptr, ptr, i64 } %33, 1
  %39 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %37, 0
  %40 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %39, ptr %38, 1
  %41 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %40, i64 %23, 2
  %42 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %41, i64 %28, 3, 0
  %43 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %42, i64 1, 4, 0
  %44 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 0
  %45 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 1
  %46 = insertvalue { ptr, ptr, i64 } undef, ptr %44, 0
  %47 = insertvalue { ptr, ptr, i64 } %46, ptr %45, 1
  %48 = insertvalue { ptr, ptr, i64 } %47, i64 0, 2
  %49 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 2
  %50 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 3, 0
  %51 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 4, 0
  %52 = extractvalue { ptr, ptr, i64 } %48, 0
  %53 = extractvalue { ptr, ptr, i64 } %48, 1
  %54 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %52, 0
  %55 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %54, ptr %53, 1
  %56 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %55, i64 %23, 2
  %57 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %56, i64 %28, 3, 0
  %58 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %57, i64 1, 4, 0
  %59 = trunc i64 %28 to i32
  %60 = insertelement <4 x i32> undef, i32 %59, i32 0
  %61 = shufflevector <4 x i32> %60, <4 x i32> undef, <4 x i32> zeroinitializer
  %62 = icmp sgt <4 x i32> %61, <i32 0, i32 1, i32 2, i32 3>
  %63 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %43, 1
  %64 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %43, 2
  %65 = getelementptr float, ptr %63, i64 %64
  %66 = getelementptr float, ptr %65, i64 0
  %67 = call <4 x float> @llvm.masked.load.v4f32.p0(ptr %66, i32 4, <4 x i1> %62, <4 x float> zeroinitializer)
  %68 = fadd <4 x float> %67, splat (float 1.000000e+00)
  %69 = fmul <4 x float> %68, splat (float 2.000000e+00)
  %70 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %58, 1
  %71 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %58, 2
  %72 = getelementptr float, ptr %70, i64 %71
  %73 = getelementptr float, ptr %72, i64 0
  call void @llvm.masked.store.v4f32.p0(<4 x float> %69, ptr %73, i32 4, <4 x i1> %62)
  %74 = add i64 %23, 4
  br label %22

75:                                               ; preds = %22
  ret void
}

define void @_mlir_ciface_elementwise(ptr %0, ptr %1) {
  %3 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %0, align 8
  %4 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %3, 0
  %5 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %3, 1
  %6 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %3, 2
  %7 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %3, 3, 0
  %8 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %3, 4, 0
  %9 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %1, align 8
  %10 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, 0
  %11 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, 1
  %12 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, 2
  %13 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, 3, 0
  %14 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, 4, 0
  call void @elementwise(ptr %4, ptr %5, i64 %6, i64 %7, i64 %8, ptr %10, ptr %11, i64 %12, i64 %13, i64 %14)
  ret void
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i64 @llvm.smin.i64(i64, i64) #0

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: read)
declare <4 x float> @llvm.masked.load.v4f32.p0(ptr nocapture, i32 immarg, <4 x i1>, <4 x float>) #1

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(argmem: write)
declare void @llvm.masked.store.v4f32.p0(<4 x float>, ptr nocapture, i32 immarg, <4 x i1>) #2

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { nocallback nofree nosync nounwind willreturn memory(argmem: read) }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(argmem: write) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
