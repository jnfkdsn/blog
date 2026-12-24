; ModuleID = 'offsets.ll'
source_filename = "offsets.ll"

define i32 @fixed(i32* %base) {
entry:
  %b = getelementptr i32, i32* %base, i64 3
  store i32 7, i32* %b, align 4
  ret i32 0
}

define i32 @variable(i32* %base, i64 %k) {
entry:
  %a = getelementptr i32, i32* %base, i64 2
  %b = getelementptr i32, i32* %base, i64 %k
  %x = load i32, i32* %a, align 4
  store i32 7, i32* %b, align 4
  %y = load i32, i32* %a, align 4
  %d = sub i32 %y, %x
  ret i32 %d
}
