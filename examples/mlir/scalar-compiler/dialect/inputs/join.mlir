func.func @join(%c: i1, %x: i32) -> i32 {
  %r = "my.scope"(%x, %c) ({
  ^bb0(%v: i32):
    %a = my.clamp %v bounds(-4, 7) : i32
    my.yield %a : i32
  }) : (i32, i1) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}
func.func @limited(%c: i1, %x: i32) -> i32 {
  %p = my.clamp %x bounds(-4, 20) : i32
  %r = "my.scope"(%p, %c) ({
  ^bb0(%v: i32):
    %a = my.clamp %v bounds(-4, 7) : i32
    my.yield %a : i32
  }) : (i32, i1) -> i32
  %k = arith.constant 100 : i32
  %cmp = arith.cmpi slt, %r, %k : i32
  %bit = arith.extui %cmp : i1 to i32
  return %bit : i32
}
