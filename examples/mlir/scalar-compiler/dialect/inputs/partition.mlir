func.func @first(%x: i32, %y: i32, %z: i32) -> i32 {
  %g:3 = "my.group_sum"(%x, %y, %z) <{groupSizes = array<i32: 1, 0, 2>}>
      : (i32, i32, i32) -> (i32, i32, i32)
  return %g#0 : i32
}
