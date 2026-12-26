; ModuleID = 'branches.ll'
source_filename = "branches.ll"

declare void @record(i32)

define i32 @quiet(i1 %c, i32 %x) {
entry:
  br label %left

left:                                             ; preds = %entry
  br label %join

right:                                            ; No predecessors!
  br label %join

join:                                             ; preds = %right, %left
  ret i32 %x
}

define i32 @sound(i1 %c, i32 %x) {
entry:
  br i1 %c, label %left, label %right

left:                                             ; preds = %entry
  call void @record(i32 %x)
  br label %join

right:                                            ; preds = %entry
  br label %join

join:                                             ; preds = %right, %left
  ret i32 %x
}

define i32 @choose(i1 %c) {
entry:
  br i1 %c, label %left, label %right

left:                                             ; preds = %entry
  br label %join

right:                                            ; preds = %entry
  br label %join

join:                                             ; preds = %right, %left
  %y = phi i32 [ 5, %left ], [ 3, %right ]
  ret i32 %y
}
