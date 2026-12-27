// Compare the two results in each function after --cse.
func.func @swap_add(%x: i32, %y: i32) -> (i32, i32) {
  %a = arith.addi %x, %y : i32
  %b = arith.addi %y, %x : i32
  return %a, %b : i32, i32
}
func.func @swap_div(%x: i32, %y: i32) -> (i32, i32) {
  %a = arith.divsi %x, %y : i32
  %b = arith.divsi %y, %x : i32
  return %a, %b : i32, i32
}
func.func @reassociate(%x: i32, %y: i32, %z: i32) -> (i32, i32) {
  %a = arith.addi %x, %y : i32
  %b = arith.addi %a, %z : i32
  %c = arith.addi %y, %z : i32
  %d = arith.addi %x, %c : i32
  return %b, %d : i32, i32
}
