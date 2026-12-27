// Noncanonical spellings, only for testing the MLIR 20.1.8 parsers.
func.func @duplicate(%x: i32) -> i1 {
  %a = my.clamp %x bounds(-4, 100) {upper = 99 : i32} : i32
  %c = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %a, %c : i32
  return %cmp : i1
}
func.func @generic(%x: i32) -> i32 {
  %a = "my.clamp"(%x) <{lower = -4 : i32, upper = 100 : i32}>
      {upper = 99 : i32} : (i32) -> i32
  return %a : i32
}
func.func @split(%x: i32, %w: i32, %y: i32) -> (i32, i32) {
  %a = my.weighted_sum inputs(%x) weights(%w, %y)
      {operandSegmentSizes = array<i32: 1, 1, 1>}
  %b = my.weighted_sum inputs(%x) weights(%w) seed
  return %a, %b : i32, i32
}
