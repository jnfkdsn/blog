; ModuleID = 'functions.c'
source_filename = "functions.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @shadow(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %x1 = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  store i32 7, i32* %x1, align 4
  %1 = load i32, i32* %x1, align 4
  %call = call i32 @outside(i32 noundef %1)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %2 = load i32, i32* %x.addr, align 4
  ret i32 %2
}

declare i32 @outside(i32 noundef) #1

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @update(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  store i32 7, i32* %x.addr, align 4
  %1 = load i32, i32* %x.addr, align 4
  %call = call i32 @outside(i32 noundef %1)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %2 = load i32, i32* %x.addr, align 4
  ret i32 %2
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @choose(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %1 = load i32, i32* %x.addr, align 4
  %add = add nsw i32 %1, 1
  store i32 %add, i32* %x.addr, align 4
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %2 = load i32, i32* %x.addr, align 4
  ret i32 %2
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @early(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %retval = alloca i32, align 4
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %if.then, label %if.end

if.then:                                          ; preds = %entry
  %1 = load i32, i32* %x.addr, align 4
  store i32 %1, i32* %retval, align 4
  br label %return

if.end:                                           ; preds = %entry
  %2 = load i32, i32* %x.addr, align 4
  %call = call i32 @outside(i32 noundef %2)
  store i32 %call, i32* %retval, align 4
  br label %return

return:                                           ; preds = %if.end, %if.then
  %3 = load i32, i32* %retval, align 4
  ret i32 %3
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @both(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %retval = alloca i32, align 4
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %if.then, label %if.else

if.then:                                          ; preds = %entry
  %1 = load i32, i32* %x.addr, align 4
  store i32 %1, i32* %retval, align 4
  br label %return

if.else:                                          ; preds = %entry
  %2 = load i32, i32* %x.addr, align 4
  %call = call i32 @outside(i32 noundef %2)
  store i32 %call, i32* %retval, align 4
  br label %return

return:                                           ; preds = %if.else, %if.then
  %3 = load i32, i32* %retval, align 4
  ret i32 %3
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @guarded(i1 noundef zeroext %c, i32 noundef %x) #0 {
entry:
  %retval = alloca i32, align 4
  %c.addr = alloca i8, align 1
  %x.addr = alloca i32, align 4
  %frombool = zext i1 %c to i8
  store i8 %frombool, i8* %c.addr, align 1
  store i32 %x, i32* %x.addr, align 4
  %0 = load i8, i8* %c.addr, align 1
  %tobool = trunc i8 %0 to i1
  br i1 %tobool, label %land.lhs.true, label %if.end

land.lhs.true:                                    ; preds = %entry
  %1 = load i32, i32* %x.addr, align 4
  %call = call i32 @outside(i32 noundef %1)
  %cmp = icmp sgt i32 %call, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:                                          ; preds = %land.lhs.true
  store i32 1, i32* %retval, align 4
  br label %return

if.end:                                           ; preds = %land.lhs.true, %entry
  store i32 0, i32* %retval, align 4
  br label %return

return:                                           ; preds = %if.end, %if.then
  %2 = load i32, i32* %retval, align 4
  ret i32 %2
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @repeat(i32 noundef %n, i32 noundef %x) #0 {
entry:
  %n.addr = alloca i32, align 4
  %x.addr = alloca i32, align 4
  %i = alloca i32, align 4
  store i32 %n, i32* %n.addr, align 4
  store i32 %x, i32* %x.addr, align 4
  store i32 0, i32* %i, align 4
  br label %while.cond

while.cond:                                       ; preds = %while.body, %entry
  %0 = load i32, i32* %i, align 4
  %1 = load i32, i32* %n.addr, align 4
  %cmp = icmp slt i32 %0, %1
  br i1 %cmp, label %while.body, label %while.end

while.body:                                       ; preds = %while.cond
  %2 = load i32, i32* %x.addr, align 4
  %add = add nsw i32 %2, 1
  store i32 %add, i32* %x.addr, align 4
  %3 = load i32, i32* %i, align 4
  %add1 = add nsw i32 %3, 1
  store i32 %add1, i32* %i, align 4
  br label %while.cond, !llvm.loop !6

while.end:                                        ; preds = %while.cond
  %4 = load i32, i32* %x.addr, align 4
  ret i32 %4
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
