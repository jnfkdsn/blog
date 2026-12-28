module {
  llvm.func @width(%arg0: i64) -> i64 {
    %0 = llvm.mlir.constant(1 : index) : i64
    %1 = llvm.add %arg0, %0 : i64
    %2 = builtin.unrealized_conversion_cast %1 : i64 to index
    %3 = builtin.unrealized_conversion_cast %2 : index to i64
    llvm.return %3 : i64
  }
  llvm.func @tiles(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(4 : i32) : i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.icmp "eq" %arg0, %1 : i32
    %3 = llvm.mlir.constant(1 : i32) : i32
    %4 = llvm.sub %arg0, %3 : i32
    %5 = llvm.udiv %4, %0 : i32
    %6 = llvm.add %5, %3 : i32
    %7 = llvm.select %2, %1, %6 : i1, i32
    llvm.return %7 : i32
  }
  llvm.func @naive(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(4 : i32) : i32
    %1 = llvm.mlir.constant(3 : i32) : i32
    %2 = llvm.add %arg0, %1 : i32
    %3 = llvm.udiv %2, %0 : i32
    llvm.return %3 : i32
  }
  llvm.func @cover(%arg0: i64) -> i64 {
    %0 = llvm.mlir.constant(0 : index) : i64
    %1 = builtin.unrealized_conversion_cast %0 : i64 to index
    %2 = builtin.unrealized_conversion_cast %1 : index to i64
    %3 = llvm.mlir.constant(4 : index) : i64
    llvm.br ^bb1(%2, %2 : i64, i64)
  ^bb1(%4: i64, %5: i64):  // 2 preds: ^bb0, ^bb2
    %6 = builtin.unrealized_conversion_cast %5 : i64 to index
    %7 = builtin.unrealized_conversion_cast %6 : index to i64
    %8 = llvm.icmp "slt" %4, %arg0 : i64
    llvm.cond_br %8, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %9 = llvm.sub %arg0, %4 : i64
    %10 = llvm.icmp "ult" %9, %3 : i64
    %11 = llvm.select %10, %9, %3 : i1, i64
    %12 = llvm.add %5, %11 : i64
    %13 = builtin.unrealized_conversion_cast %12 : i64 to index
    %14 = builtin.unrealized_conversion_cast %13 : index to i64
    %15 = llvm.add %4, %3 : i64
    %16 = builtin.unrealized_conversion_cast %15 : i64 to index
    %17 = builtin.unrealized_conversion_cast %16 : index to i64
    llvm.br ^bb1(%17, %14 : i64, i64)
  ^bb3:  // pred: ^bb1
    llvm.return %7 : i64
  }
  llvm.func @signed(%arg0: i32) -> i1 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.icmp "slt" %arg0, %0 : i32
    llvm.return %1 : i1
  }
  llvm.func @unsigned(%arg0: i32) -> i1 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.icmp "ult" %arg0, %0 : i32
    llvm.return %1 : i1
  }
}
