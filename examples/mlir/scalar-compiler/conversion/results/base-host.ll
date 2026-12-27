; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"

declare i32 @outside(i32)

define i32 @decide(i1 %0, i32 %1) {
  %3 = call i32 @outside(i32 %1)
  %4 = call i32 @llvm.smax.i32(i32 %3, i32 0)
  %5 = call i32 @llvm.smin.i32(i32 %4, i32 99)
  br i1 %0, label %6, label %10

6:                                                ; preds = %2
  %7 = call i32 @outside(i32 %5)
  %8 = call i32 @llvm.smax.i32(i32 %7, i32 0)
  %9 = call i32 @llvm.smin.i32(i32 %8, i32 7)
  br label %11

10:                                               ; preds = %2
  br label %11

11:                                               ; preds = %6, %10
  %12 = phi i32 [ %5, %10 ], [ %9, %6 ]
  br label %13

13:                                               ; preds = %11
  %14 = icmp slt i32 %12, 100
  br i1 %14, label %15, label %17

15:                                               ; preds = %13
  %16 = call i32 @outside(i32 %12)
  br label %19

17:                                               ; preds = %13
  %18 = call i32 @outside(i32 404)
  br label %19

19:                                               ; preds = %15, %17
  %20 = phi i32 [ %12, %17 ], [ %16, %15 ]
  br label %21

21:                                               ; preds = %19
  ret i32 %20
}

define i32 @host_decide(i32 %0, i32 %1) {
  %3 = icmp ne i32 %0, 0
  %4 = call i32 @decide(i1 %3, i32 %1)
  ret i32 %4
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #0

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smin.i32(i32, i32) #0

attributes #0 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
