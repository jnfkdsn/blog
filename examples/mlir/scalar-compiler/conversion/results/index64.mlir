module {
  llvm.func @pass(%arg0: i64) -> i64 {
    llvm.return %arg0 : i64
  }
}
