// Intentionally rejected. The two tests use the very same boolean.
func.func @twice(%c: i1, %x0: i32) -> i32 {
  cf.cond_br %c, ^T, ^F
^T:
  %one = arith.constant 1 : i32
  %x1 = arith.addi %x0, %one : i32
  cf.br ^J
^F:
  cf.br ^J
^J:
  cf.cond_br %c, ^U, ^V
^U:
  return %x1 : i32
^V:
  return %x0 : i32
}
