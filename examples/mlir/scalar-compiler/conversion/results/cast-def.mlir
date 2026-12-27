module {
  func.func private @keep(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
  func.func @both(%arg0: i32) -> i32 {
    %0 = my.limit %arg0 bounds(<-4, 7>) : <-4, 7>
    %1 = builtin.unrealized_conversion_cast %0 : !my.range<-4, 7> to i32
    %2 = call @keep(%1) : (i32) -> i32
    %3 = arith.addi %1, %2 : i32
    return %3 : i32
  }
}
