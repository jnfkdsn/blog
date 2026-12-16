; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

declare i32 @outside(i32)

define i32 @nested(i1 %0, i32 %1) {
  br i1 %0, label %3, label %14

3:                                                ; preds = %2
  %4 = icmp sgt i32 %1, 0
  br i1 %4, label %5, label %7

5:                                                ; preds = %3
  %6 = call i32 @outside(i32 %1)
  br label %11

7:                                                ; preds = %3
  %8 = add i32 %1, 1
  %9 = call i32 @outside(i32 %8)
  %10 = call i32 @outside(i32 7)
  br label %11

11:                                               ; preds = %5, %7
  %12 = phi i32 [ %10, %7 ], [ %6, %5 ]
  br label %13

13:                                               ; preds = %11
  br label %17

14:                                               ; preds = %2
  %15 = call i32 @outside(i32 %1)
  %16 = call i32 @outside(i32 7)
  br label %17

17:                                               ; preds = %13, %14
  %18 = phi i32 [ %16, %14 ], [ %12, %13 ]
  br label %19

19:                                               ; preds = %17
  ret i32 %18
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
  br label %9

9:                                                ; preds = %7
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
