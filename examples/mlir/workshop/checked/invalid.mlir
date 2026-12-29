// A verifier probe. The enclosing function promises an i32 result.
module {
  func.func @bad(%x: i32) -> i32 {
    %cond = arith.cmpi eq, %x, %x : i32
    return %cond : i1
  }
}
