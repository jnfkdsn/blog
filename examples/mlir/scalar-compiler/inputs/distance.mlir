func.func @distance(%x: i32, %y: i32) -> i32 {
  %z = arith.constant 0 : i32
  %cond = arith.cmpi slt, %x, %z : i32
  %a = scf.if %cond -> (i32) {
    %neg = arith.subi %z, %x : i32
    scf.yield %neg : i32
  } else {
    scf.yield %x : i32
  }
  return %a : i32
}
