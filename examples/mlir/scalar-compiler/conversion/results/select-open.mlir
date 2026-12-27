module {
  func.func @pick(%arg0: i1, %arg1: i32) -> i32 {
    %c2_i32 = arith.constant 2 : i32
    %c-4_i32 = arith.constant -4 : i32
    %c7_i32 = arith.constant 7 : i32
    %0 = arith.maxsi %arg1, %c-4_i32 : i32
    %1 = arith.minsi %0, %c7_i32 : i32
    %2 = my.limit %1 bounds(<-4, 7>) : <-4, 7>
    %c-4_i32_0 = arith.constant -4 : i32
    %c7_i32_1 = arith.constant 7 : i32
    %3 = arith.maxsi %c2_i32, %c-4_i32_0 : i32
    %4 = arith.minsi %3, %c7_i32_1 : i32
    %5 = my.limit %4 bounds(<-4, 7>) : <-4, 7>
    %6 = arith.select %arg0, %2, %5 : !my.range<-4, 7>
    %7 = my.as_int %6 : <-4, 7>
    return %7 : i32
  }
}
