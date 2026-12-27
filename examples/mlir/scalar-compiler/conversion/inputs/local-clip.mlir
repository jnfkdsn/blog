// The caller is identical to @known in library.mlir. Here clip99 is local.
func.func private @clip99(%x: i32) -> i32 {
  return %x : i32
}

func.func @known(%x: i32) -> i32 {
  %a = func.call @clip99(%x) : (i32) -> i32
  %c = arith.constant 100 : i32
  %below = arith.cmpi slt, %a, %c : i32
  %r = arith.extui %below : i1 to i32
  return %r : i32
}
