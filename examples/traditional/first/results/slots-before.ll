; ModuleID = 'slots.c'
source_filename = "slots.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @local(i1 noundef zeroext %c, i32 noundef %x) #0 {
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
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %1 = load i32, i32* %x.addr, align 4
  ret i32 %1
}

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @address_taken(i1 noundef zeroext %c, i32 noundef %x) #0 {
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
  call void @change(i32* noundef %x.addr)
  br label %if.end

if.end:                                           ; preds = %if.then, %entry
  %1 = load i32, i32* %x.addr, align 4
  ret i32 %1
}

declare void @change(i32* noundef) #1

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @observed(i32 noundef %x) #0 {
entry:
  %x.addr = alloca i32, align 4
  %y = alloca i32, align 4
  store i32 %x, i32* %x.addr, align 4
  %0 = load i32, i32* %x.addr, align 4
  store volatile i32 %0, i32* %y, align 4
  %1 = load volatile i32, i32* %y, align 4
  ret i32 %1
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
