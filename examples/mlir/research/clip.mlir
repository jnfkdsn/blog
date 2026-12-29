module {
  func.func @sample(%x: i4) -> i1 {
    %l = arith.constant -2 : i4
    %u = arith.constant 3 : i4
    %t = arith.constant 4 : i4
    %a = arith.maxsi %x, %l : i4
    %y = arith.minsi %a, %u : i4
    %ok = arith.cmpi slt, %y, %t : i4
    return %ok : i1
  }
}
