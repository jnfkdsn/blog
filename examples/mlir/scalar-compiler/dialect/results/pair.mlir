module {
  func.func @pair(%arg0: i32, %arg1: i32) -> i32 {
    %c1 = arith.constant 1 : index
    %0 = arith.index_cast %arg0 : i32 to index
    %1 = arith.index_cast %arg1 : i32 to index
    %2 = arith.cmpi eq, %1, %c1 : index
    %3 = arith.select %2, %0, %1 : index
    %4 = arith.cmpi eq, %0, %c1 : index
    %5 = arith.cmpi eq, %0, %3 : index
    %6 = arith.ori %4, %5 : i1
    %7 = arith.cmpi eq, %1, %c1 : index
    %8 = arith.cmpi eq, %1, %3 : index
    %9 = arith.ori %7, %8 : i1
    %10 = arith.andi %6, %9 : i1
    %11 = arith.extui %10 : i1 to i32
    return %11 : i32
  }
}
