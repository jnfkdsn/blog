module {
  func.func @clip(%arg0: i32) -> i32 {
    %0 = my.limit %arg0 bounds(<-4, 7>) : <-4, 7>
    %1 = my.as_int %0 : <-4, 7>
    return %1 : i32
  }
}
