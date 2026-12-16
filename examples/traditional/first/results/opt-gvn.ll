; ModuleID = 'memory-join.ll'
source_filename = "memory-join.ll"

define i32 @read_after(i32* %a, i32* %b, i1 %change) {
entry:
  store i32 7, i32* %a, align 4
  br i1 %change, label %write, label %join

write:                                            ; preds = %entry
  store i32 9, i32* %b, align 4
  %v.pre = load i32, i32* %a, align 4
  br label %join

join:                                             ; preds = %write, %entry
  %v = phi i32 [ %v.pre, %write ], [ 7, %entry ]
  ret i32 %v
}

define i32 @separate(i32* noalias %a, i32* %b, i1 %change) {
entry:
  store i32 7, i32* %a, align 4
  br i1 %change, label %write, label %join

write:                                            ; preds = %entry
  store i32 9, i32* %b, align 4
  br label %join

join:                                             ; preds = %write, %entry
  ret i32 7
}
