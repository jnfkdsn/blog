; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define [2 x <3 x i32>] @keep([2 x <3 x i32>] %0, <3 x i32> %1) {
  %3 = insertvalue [2 x <3 x i32>] %0, <3 x i32> %1, 1
  ret [2 x <3 x i32>] %3
}

define [3 x <2 x i32>] @reshape([2 x <3 x i32>] %0) {
  %2 = extractvalue [2 x <3 x i32>] %0, 0
  %3 = extractelement <3 x i32> %2, i64 0
  %4 = insertelement <2 x i32> zeroinitializer, i32 %3, i64 0
  %5 = insertvalue [3 x <2 x i32>] zeroinitializer, <2 x i32> %4, 0
  %6 = extractvalue [2 x <3 x i32>] %0, 0
  %7 = extractelement <3 x i32> %6, i64 1
  %8 = insertelement <2 x i32> %4, i32 %7, i64 1
  %9 = insertvalue [3 x <2 x i32>] %5, <2 x i32> %8, 0
  %10 = extractvalue [2 x <3 x i32>] %0, 0
  %11 = extractelement <3 x i32> %10, i64 2
  %12 = insertelement <2 x i32> zeroinitializer, i32 %11, i64 0
  %13 = insertvalue [3 x <2 x i32>] %9, <2 x i32> %12, 1
  %14 = extractvalue [2 x <3 x i32>] %0, 1
  %15 = extractelement <3 x i32> %14, i64 0
  %16 = insertelement <2 x i32> %12, i32 %15, i64 1
  %17 = insertvalue [3 x <2 x i32>] %13, <2 x i32> %16, 1
  %18 = extractvalue [2 x <3 x i32>] %0, 1
  %19 = extractelement <3 x i32> %18, i64 1
  %20 = insertelement <2 x i32> zeroinitializer, i32 %19, i64 0
  %21 = insertvalue [3 x <2 x i32>] %17, <2 x i32> %20, 2
  %22 = extractvalue [2 x <3 x i32>] %0, 1
  %23 = extractelement <3 x i32> %22, i64 2
  %24 = insertelement <2 x i32> %20, i32 %23, i64 1
  %25 = insertvalue [3 x <2 x i32>] %21, <2 x i32> %24, 2
  ret [3 x <2 x i32>] %25
}

define [3 x <2 x i32>] @turn([2 x <3 x i32>] %0) {
  %2 = extractvalue [2 x <3 x i32>] %0, 0
  %3 = extractelement <3 x i32> %2, i64 0
  %4 = insertelement <2 x i32> zeroinitializer, i32 %3, i64 0
  %5 = insertvalue [3 x <2 x i32>] zeroinitializer, <2 x i32> %4, 0
  %6 = extractvalue [2 x <3 x i32>] %0, 0
  %7 = extractelement <3 x i32> %6, i64 1
  %8 = insertelement <2 x i32> zeroinitializer, i32 %7, i64 0
  %9 = insertvalue [3 x <2 x i32>] %5, <2 x i32> %8, 1
  %10 = extractvalue [2 x <3 x i32>] %0, 0
  %11 = extractelement <3 x i32> %10, i64 2
  %12 = insertelement <2 x i32> zeroinitializer, i32 %11, i64 0
  %13 = insertvalue [3 x <2 x i32>] %9, <2 x i32> %12, 2
  %14 = extractvalue [2 x <3 x i32>] %0, 1
  %15 = extractelement <3 x i32> %14, i64 0
  %16 = insertelement <2 x i32> %4, i32 %15, i64 1
  %17 = insertvalue [3 x <2 x i32>] %13, <2 x i32> %16, 0
  %18 = extractvalue [2 x <3 x i32>] %0, 1
  %19 = extractelement <3 x i32> %18, i64 1
  %20 = insertelement <2 x i32> %8, i32 %19, i64 1
  %21 = insertvalue [3 x <2 x i32>] %17, <2 x i32> %20, 1
  %22 = extractvalue [2 x <3 x i32>] %0, 1
  %23 = extractelement <3 x i32> %22, i64 2
  %24 = insertelement <2 x i32> %12, i32 %23, i64 1
  %25 = insertvalue [3 x <2 x i32>] %21, <2 x i32> %24, 2
  ret [3 x <2 x i32>] %25
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
