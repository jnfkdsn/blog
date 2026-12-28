; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define float @sum(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4) {
  %6 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %0, 0
  %7 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, ptr %1, 1
  %8 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %7, i64 %2, 2
  %9 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %8, i64 %3, 3, 0
  %10 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, i64 %4, 4, 0
  %11 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %10, 1
  %12 = getelementptr float, ptr %11, i64 0
  %13 = load <4 x float>, ptr %12, align 4
  %14 = call float @llvm.vector.reduce.fadd.v4f32(float 0.000000e+00, <4 x float> %13)
  ret float %14
}

define float @_mlir_ciface_sum(ptr %0) {
  %2 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %0, align 8
  %3 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 0
  %4 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 1
  %5 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 2
  %6 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 3, 0
  %7 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 4, 0
  %8 = call float @sum(ptr %3, ptr %4, i64 %5, i64 %6, i64 %7)
  ret float %8
}

define float @pair(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4) {
  %6 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } undef, ptr %0, 0
  %7 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %6, ptr %1, 1
  %8 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %7, i64 %2, 2
  %9 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %8, i64 %3, 3, 0
  %10 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %9, i64 %4, 4, 0
  %11 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %10, 1
  %12 = getelementptr float, ptr %11, i64 0
  %13 = load <4 x float>, ptr %12, align 4
  %14 = extractelement <4 x float> %13, i64 0
  %15 = extractelement <4 x float> %13, i64 1
  %16 = extractelement <4 x float> %13, i64 2
  %17 = extractelement <4 x float> %13, i64 3
  %18 = fadd float %14, %16
  %19 = fadd float %15, %17
  %20 = fadd float %18, %19
  ret float %20
}

define float @_mlir_ciface_pair(ptr %0) {
  %2 = load { ptr, ptr, i64, [1 x i64], [1 x i64] }, ptr %0, align 8
  %3 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 0
  %4 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 1
  %5 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 2
  %6 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 3, 0
  %7 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %2, 4, 0
  %8 = call float @pair(ptr %3, ptr %4, i64 %5, i64 %6, i64 %7)
  ret float %8
}

define float @separate(float %0, float %1, float %2) {
  %4 = fmul float %0, %1
  %5 = fadd float %4, %2
  ret float %5
}

define float @_mlir_ciface_separate(float %0, float %1, float %2) {
  %4 = call float @separate(float %0, float %1, float %2)
  ret float %4
}

define float @single(float %0, float %1, float %2) {
  %4 = call float @llvm.fma.f32(float %0, float %1, float %2)
  ret float %4
}

define float @_mlir_ciface_single(float %0, float %1, float %2) {
  %4 = call float @single(float %0, float %1, float %2)
  ret float %4
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.vector.reduce.fadd.v4f32(float, <4 x float>) #0

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare float @llvm.fma.f32(float, float, float) #0

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
