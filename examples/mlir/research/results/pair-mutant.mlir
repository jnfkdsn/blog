module {
  func.func @sample(%arg0: i4) -> i1 {
    %true = arith.constant false
    return %true : i1
  }
}
