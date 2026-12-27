func.func @choose(%c: i1, %x: i32) -> i32 {
  %one = arith.constant 1 : i32
  cf.cond_br %c, ^left, ^right
^left:
  %a = arith.addi %x, %one : i32
  cf.br ^join(%a : i32)
^right:
  cf.br ^join(%one : i32)
^join(%v: i32):
  %s = arith.addi %v, %x : i32
  return %s : i32
}
