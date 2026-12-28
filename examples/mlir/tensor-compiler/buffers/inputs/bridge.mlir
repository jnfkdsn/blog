llvm.func @bridge(%x: i32) -> i64 {
  %y = builtin.unrealized_conversion_cast %x : i32 to i64
  llvm.return %y : i64
}
