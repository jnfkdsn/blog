module {
  func.func @bad(%cond: i1, %x: i32) -> i32 {
    cf.cond_br %cond, ^left, ^right
  ^left:
    %one = arith.constant 1 : i32
    %only_left = arith.addi %x, %one : i32
    cf.br ^join
  ^right:
    cf.br ^join
  ^join:
    return %only_left : i32
  }
}
