#loc = loc("add.toy":1:1)
module {
  func.func @add_one(%arg0: i32 loc("add.toy":1:1)) -> i32 {
    %c1_i32 = arith.constant 1 : i32 loc(#loc1)
    %0 = arith.addi %arg0, %c1_i32 : i32 loc(#loc2)
    return %0 : i32 loc(#loc3)
  } loc(#loc)
} loc(#loc)
#loc1 = loc("add.toy":2:20)
#loc2 = loc("add.toy":2:18)
#loc3 = loc("add.toy":3:3)
