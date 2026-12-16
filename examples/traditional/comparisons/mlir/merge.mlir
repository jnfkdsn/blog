// Inputs are restricted to non-overflowing increments, as in functions.c.
module {
  func.func @choose(%c: i1, %x0: i32) -> i32 {
    cf.cond_br %c, ^T, ^F
  ^T:
    %one = arith.constant 1 : i32
    %x1 = arith.addi %x0, %one : i32
    cf.br ^J(%x1 : i32)
  ^F:
    cf.br ^J(%x0 : i32)
  ^J(%x2: i32):
    return %x2 : i32
  }

  func.func @repeat(%n: i32, %x0: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    cf.br ^H(%zero, %x0 : i32, i32)
  ^H(%i: i32, %x: i32):
    %more = arith.cmpi slt, %i, %n : i32
    cf.cond_br %more, ^B, ^X
  ^B:
    %next = arith.addi %x, %one : i32
    %step = arith.addi %i, %one : i32
    cf.br ^H(%step, %next : i32, i32)
  ^X:
    return %x : i32
  }
}
