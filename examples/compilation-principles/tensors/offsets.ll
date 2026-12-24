define i32 @fixed(i32* %base) {
entry:
  %a = getelementptr i32, i32* %base, i64 2
  %b = getelementptr i32, i32* %base, i64 3
  %x = load i32, i32* %a
  store i32 7, i32* %b
  %y = load i32, i32* %a
  %d = sub i32 %y, %x
  ret i32 %d
}

define i32 @variable(i32* %base, i64 %k) {
entry:
  %a = getelementptr i32, i32* %base, i64 2
  %b = getelementptr i32, i32* %base, i64 %k
  %x = load i32, i32* %a
  store i32 7, i32* %b
  %y = load i32, i32* %a
  %d = sub i32 %y, %x
  ret i32 %d
}
