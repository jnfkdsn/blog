func.func private @outside(i32) -> i32
func.func @once(%x: i32) -> i32 {
  %r = "my.scope"(%x) ({
  ^bb0(%v: i32):
    %two = arith.constant 2 : i32
    %sum = my.add %v, %two : i32
    my.yield %sum : i32
  }) : (i32) -> i32
  return %r : i32
}
func.func @guarded(%c: i1, %x: i32) -> i32 {
  %r = "my.scope"(%x, %c) ({
  ^bb0(%v: i32):
    %seen = func.call @outside(%v) : (i32) -> i32
    %two = arith.constant 2 : i32
    %sum = my.add %v, %two : i32
    my.yield %sum : i32
  }) : (i32, i1) -> i32
  return %r : i32
}
