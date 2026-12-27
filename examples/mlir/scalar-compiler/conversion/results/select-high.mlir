module {
  func.func @pick(%arg0: i1, %arg1: i32) -> i32 {
    %c2_i32 = arith.constant 2 : i32
    %0 = my.limit %arg1 bounds(<-4, 7>) : <-4, 7>
    %1 = my.limit %c2_i32 bounds(<-4, 7>) : <-4, 7>
    %2 = arith.select %arg0, %0, %1 : !my.range<-4, 7>
    %3 = my.as_int %2 : <-4, 7>
    return %3 : i32
  }
}
