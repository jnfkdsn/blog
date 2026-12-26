; LLVM 14. Compare an unused result with a call and a live phi.
declare void @record(i32)

define i32 @quiet(i1 %c, i32 %x) {
entry:
  br i1 %c, label %left, label %right
left:
  %unused = icmp slt i32 %x, 4
  br label %join
right:
  br label %join
join:
  ret i32 %x
}

define i32 @sound(i1 %c, i32 %x) {
entry:
  br i1 %c, label %left, label %right
left:
  call void @record(i32 %x)
  br label %join
right:
  br label %join
join:
  ret i32 %x
}

define i32 @choose(i1 %c) {
entry:
  br i1 %c, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %y = phi i32 [5, %left], [3, %right]
  ret i32 %y
}
