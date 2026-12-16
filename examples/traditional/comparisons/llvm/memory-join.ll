; LLVM 14 typed pointers. Valid normal accesses only, no toy-language bounds checks.
define i32 @read_after(i32* %a, i32* %b, i1 %change) {
entry:
  store i32 7, i32* %a
  br i1 %change, label %write, label %join
write:
  store i32 9, i32* %b
  br label %join
join:
  %v = load i32, i32* %a
  ret i32 %v
}

define i32 @separate(i32* noalias %a, i32* %b, i1 %change) {
entry:
  store i32 7, i32* %a
  br i1 %change, label %write, label %join
write:
  store i32 9, i32* %b
  br label %join
join:
  %v = load i32, i32* %a
  ret i32 %v
}
