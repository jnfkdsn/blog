; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

define i64 @width(i64 %0) {
  %2 = add i64 %0, 1
  ret i64 %2
}

define i32 @tiles(i32 %0) {
  %2 = icmp eq i32 %0, 0
  %3 = sub i32 %0, 1
  %4 = udiv i32 %3, 4
  %5 = add i32 %4, 1
  %6 = select i1 %2, i32 0, i32 %5
  ret i32 %6
}

define i32 @naive(i32 %0) {
  %2 = add i32 %0, 3
  %3 = udiv i32 %2, 4
  ret i32 %3
}

define i64 @cover(i64 %0) {
  br label %2

2:                                                ; preds = %6, %1
  %3 = phi i64 [ %11, %6 ], [ 0, %1 ]
  %4 = phi i64 [ %10, %6 ], [ 0, %1 ]
  %5 = icmp slt i64 %3, %0
  br i1 %5, label %6, label %12

6:                                                ; preds = %2
  %7 = sub i64 %0, %3
  %8 = icmp ult i64 %7, 4
  %9 = select i1 %8, i64 %7, i64 4
  %10 = add i64 %4, %9
  %11 = add i64 %3, 4
  br label %2

12:                                               ; preds = %2
  ret i64 %4
}

define i1 @signed(i32 %0) {
  %2 = icmp slt i32 %0, 1
  ret i1 %2
}

define i1 @unsigned(i32 %0) {
  %2 = icmp ult i32 %0, 1
  ret i1 %2
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
