; ModuleID = 'results/original.ll'
source_filename = "functions.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @shadow(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %call = call i32 @outside(i32 noundef 7)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  ret i32 %x
}

declare i32 @outside(i32 noundef) #1

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @update(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %call = call i32 @outside(i32 noundef 7)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %x.addr.0 = phi i32 [ 7, %if.then ], [ %x, %entry ]
  ret i32 %x.addr.0
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @choose(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %add = add nsw i32 %x, 1
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %x.addr.0 = phi i32 [ %add, %if.then ], [ %x, %entry ]
  ret i32 %x.addr.0
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @early(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  br label %return

if.end:                                           ; preds = %entry
  %call = call i32 @outside(i32 noundef %x)
  br label %return

return:                                           ; preds = %if.end, %if.then
  %retval.0 = phi i32 [ %x, %if.then ], [ %call, %if.end ]
  ret i32 %retval.0
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @both(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %if.then, label %if.else

if.then:                                          ; preds = %entry
  br label %return

if.else:                                          ; preds = %entry
  %call = call i32 @outside(i32 noundef %x)
  br label %return

return:                                           ; preds = %if.else, %if.then
  %retval.0 = phi i32 [ %x, %if.then ], [ %call, %if.else ]
  ret i32 %retval.0
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @guarded(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %frombool = zext i1 %c to i8
  %tobool = trunc i8 %frombool to i1
  br i1 %tobool, label %land.lhs.true, label %if.end

land.lhs.true:                                    ; preds = %entry
  %call = call i32 @outside(i32 noundef %x)
  %cmp = icmp sgt i32 %call, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %land.lhs.true
  br label %return

if.end:                                           ; preds = %land.lhs.true, %entry
  br label %return

return:                                           ; preds = %if.end, %if.then
  %retval.0 = phi i32 [ 1, %if.then ], [ 0, %if.end ]
  ret i32 %retval.0
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @repeat(i32 noundef %n, i32 noundef %x) #0 {
entry:
  br label %while.cond

while.cond:                                       ; preds = %while.body, %entry
  %x.addr.0 = phi i32 [ %x, %entry ], [ %add, %while.body ]
  %i.0 = phi i32 [ 0, %entry ], [ %add1, %while.body ]
  %cmp = icmp slt i32 %i.0, %n
  br i1 %cmp, label %while.body, label %while.end

while.body:                                       ; preds = %while.cond
  %add = add nsw i32 %x.addr.0, 1
  %add1 = add nsw i32 %i.0, 1
  br label %while.cond, !llvm.loop !6

while.end:                                        ; preds = %while.cond
  ret i32 %x.addr.0
}

attributes #0 = { noinline nounwind uwtable "frame-pointer"="all" "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.ident = !{!5}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 7, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 1}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{!"Ubuntu clang version 14.0.0-1ubuntu1.1"}
!6 = distinct !{!6, !7}
!7 = !{!"llvm.loop.mustprogress"}
