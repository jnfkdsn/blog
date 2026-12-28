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
  %22 = urem i64 %21, 4
  %23 = sub i64 %21, %22
  br label %24

24:                                               ; preds = %27, %10
  %25 = phi i64 [ %35, %27 ], [ 0, %10 ]
  %26 = icmp slt i64 %25, %23
  br i1 %26, label %27, label %36

27:                                               ; preds = %24
  %28 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 1
  %29 = getelementptr float, ptr %28, i64 %25
  %30 = load <4 x float>, ptr %29, align 4
  %31 = fadd <4 x float> %30, splat (float 1.000000e+00)
  %32 = fmul <4 x float> %31, splat (float 2.000000e+00)
  %33 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 1
  %34 = getelementptr float, ptr %33, i64 %25
  store <4 x float> %32, ptr %34, align 4
  %35 = add i64 %25, 4
  br label %24

36:                                               ; preds = %24
  br label %37

37:                                               ; preds = %40, %36
  %38 = phi i64 [ %48, %40 ], [ %23, %36 ]
  %39 = icmp slt i64 %38, %21
  br i1 %39, label %40, label %49

40:                                               ; preds = %37
  %41 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %20, 1
  %42 = getelementptr float, ptr %41, i64 %38
  %43 = load float, ptr %42, align 4
  %44 = fadd float %43, 1.000000e+00
  %45 = fmul float %44, 2.000000e+00
  %46 = extractvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %15, 1
  %47 = getelementptr float, ptr %46, i64 %38
  store float %45, ptr %47, align 4
  %48 = add i64 %38, 1
  br label %37

49:                                               ; preds = %37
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

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
