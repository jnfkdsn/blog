// No canonicalization. Keep the producer and the order of the operands visible.
module {
  func.func private @outside(i32) -> i32
  func.func @right99(%x: i32) -> i1 {
    %u = arith.constant 99 : i32
    %t = arith.minsi %x, %u : i32
    %lim = arith.constant 100 : i32
    %ok = arith.cmpi slt, %t, %lim : i32
    return %ok : i1
  }
  func.func @left99(%x: i32) -> i1 {
    %u = arith.constant 99 : i32
    %t = arith.minsi %u, %x : i32
    %lim = arith.constant 100 : i32
    %ok = arith.cmpi slt, %t, %lim : i32
    return %ok : i1
  }
  func.func @left100(%x: i32) -> i1 {
    %u = arith.constant 100 : i32
    %t = arith.minsi %u, %x : i32
    %ok = arith.cmpi slt, %t, %u : i32
    return %ok : i1
  }
  func.func @through_join(%x: i32, %c: i1) -> i1 {
    %lo = arith.constant 7 : i32
    %hi = arith.constant 99 : i32
    cf.cond_br %c, ^a, ^b
  ^a:
    cf.br ^merge(%lo : i32)
  ^b:
    cf.br ^merge(%hi : i32)
  ^merge(%u: i32):
    %t = arith.minsi %x, %u : i32
    %lim = arith.constant 100 : i32
    %ok = arith.cmpi slt, %t, %lim : i32
    return %ok : i1
  }
  func.func @correlated(%c: i1) -> i1 {
    %lo = arith.constant 99 : i32
    %hi = arith.constant 100 : i32
    cf.cond_br %c, ^a, ^b
  ^a:
    cf.br ^merge(%lo, %hi : i32, i32)
  ^b:
    cf.br ^merge(%hi, %lo : i32, i32)
  ^merge(%u: i32, %v: i32):
    %t = arith.minsi %u, %v : i32
    %ok = arith.cmpi slt, %t, %hi : i32
    return %ok : i1
  }
  func.func @before_join(%c: i1) -> i1 {
    %lo = arith.constant 99 : i32
    %hi = arith.constant 100 : i32
    cf.cond_br %c, ^a, ^b
  ^a:
    %x = arith.minsi %lo, %hi : i32
    cf.br ^merge(%x : i32)
  ^b:
    %y = arith.minsi %hi, %lo : i32
    cf.br ^merge(%y : i32)
  ^merge(%t: i32):
    %ok = arith.cmpi slt, %t, %hi : i32
    return %ok : i1
  }
}
