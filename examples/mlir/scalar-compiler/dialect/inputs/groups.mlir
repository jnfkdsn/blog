func.func @groups(%x: i32, %y: i32, %w: i32) -> (i32, i32, i32, i32, i32, i32) {
  %a = my.weighted_sum inputs(%x) weights(%w) seed %y {course.note = "keep"}
  %b = my.weighted_sum inputs() weights() {scale = 2 : i32}
  %g:3 = "my.group_sum"(%x, %y, %w) <{groupSizes = array<i32: 1, 0, 2>}>
      : (i32, i32, i32) -> (i32, i32, i32)
  %c = my.identity same %x {course.tag = "v"} : i32
  return %a, %b, %g#0, %g#1, %g#2, %c : i32, i32, i32, i32, i32, i32
}
