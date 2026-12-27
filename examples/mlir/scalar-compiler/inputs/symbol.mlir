func.func private @step(%x: i32) -> i32 {
  return %x : i32
}
func.func @client(%x: i32) -> i32 {
  %a = func.call @step(%x) : (i32) -> i32
  return %a : i32
}
