; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

declare i32 @outside(i32)

define i32 @nested(i1 %0, i32 %1) {
  br i1 %0, label %3, label %5

3:                                                ; preds = %2
  %4 = icmp sgt i32 %1, 0
  br i1 %4, label %6, label %8

5:                                                ; preds = %2
  br label %10

6:                                                ; preds = %3
  %7 = call i32 @outside(i32 %1)
  ret i32 %7

8:                                                ; preds = %3
  %9 = add i32 %1, 1
  br label %10

10:                                               ; preds = %8, %5
  %11 = phi i32 [ %9, %8 ], [ %1, %5 ]
  %12 = call i32 @outside(i32 %11)
  %13 = call i32 @outside(i32 7)
  ret i32 %13
}

define i32 @shadow(i1 %0, i32 %1) {
  br i1 %0, label %3, label %6

3:                                                ; preds = %2
  %4 = add i32 %1, 1
  %5 = call i32 @outside(i32 %4)
  br label %7

6:                                                ; preds = %2
  br label %7

7:                                                ; preds = %3, %6
  ret i32 %1
}

define i32 @update(i1 %0, i32 %1) {
  br i1 %0, label %3, label %6

3:                                                ; preds = %2
  %4 = add i32 %1, 1
  %5 = call i32 @outside(i32 %4)
  br label %7

6:                                                ; preds = %2
  br label %7

7:                                                ; preds = %3, %6
  %8 = phi i32 [ %1, %6 ], [ %4, %3 ]
  ret i32 %8
}

define i32 @host_nested(i32 %0, i32 %1) {
  %3 = icmp ne i32 %0, 0
  %4 = call i32 @nested(i1 %3, i32 %1)
  ret i32 %4
}

define i32 @host_shadow(i32 %0, i32 %1) {
  %3 = icmp ne i32 %0, 0
  %4 = call i32 @shadow(i1 %3, i32 %1)
  ret i32 %4
}

define i32 @host_update(i32 %0, i32 %1) {
  %3 = icmp ne i32 %0, 0
  %4 = call i32 @update(i1 %3, i32 %1)
  ret i32 %4
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
