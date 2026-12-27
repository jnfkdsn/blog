module {
  func.func private @keep(%arg0: i32) -> i32 {
    return %arg0 : i32
  }
  func.func @both(%arg0: i32) -> i32 {
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %arg0, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    %2 = builtin.unrealized_conversion_cast %1 : i32 to !my.range<-4, 7>
    %3 = my.as_int %2 : <-4, 7>
    %4 = call @keep(%1) : (i32) -> i32
    %5 = builtin.unrealized_conversion_cast %4 : i32 to !my.range<-4, 7>
    %6 = my.as_int %5 : <-4, 7>
    %7 = arith.addi %3, %6 : i32
    return %7 : i32
  }
}
