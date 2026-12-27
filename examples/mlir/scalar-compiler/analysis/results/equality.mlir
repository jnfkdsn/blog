module {
  func.func @swap_add(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %0 = arith.addi %arg0, %arg1 : i32
    return %0, %0 : i32, i32
  }
  func.func @swap_div(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %0 = arith.divsi %arg0, %arg1 : i32
    %1 = arith.divsi %arg1, %arg0 : i32
    return %0, %1 : i32, i32
  }
  func.func @reassociate(%arg0: i32, %arg1: i32, %arg2: i32) -> (i32, i32) {
    %0 = arith.addi %arg0, %arg1 : i32
    %1 = arith.addi %0, %arg2 : i32
    %2 = arith.addi %arg1, %arg2 : i32
    %3 = arith.addi %arg0, %2 : i32
    return %1, %3 : i32, i32
  }
}
