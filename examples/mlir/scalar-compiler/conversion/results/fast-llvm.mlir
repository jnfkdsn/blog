module {
  llvm.func @outside(i32) -> i32 attributes {sym_visibility = "private"}
  llvm.func @decide(%arg0: i1, %arg1: i32) -> i32 {
    %0 = llvm.call @outside(%arg1) : (i32) -> i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.constant(99 : i32) : i32
    %3 = llvm.intr.smax(%0, %1) : (i32, i32) -> i32
    %4 = llvm.intr.smin(%3, %2) : (i32, i32) -> i32
    llvm.cond_br %arg0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %5 = llvm.call @outside(%4) : (i32) -> i32
    %6 = llvm.mlir.constant(0 : i32) : i32
    %7 = llvm.mlir.constant(7 : i32) : i32
    %8 = llvm.intr.smax(%5, %6) : (i32, i32) -> i32
    %9 = llvm.intr.smin(%8, %7) : (i32, i32) -> i32
    llvm.br ^bb3(%9 : i32)
  ^bb2:  // pred: ^bb0
    llvm.br ^bb3(%4 : i32)
  ^bb3(%10: i32):  // 2 preds: ^bb1, ^bb2
    llvm.br ^bb4
  ^bb4:  // pred: ^bb3
    %11 = llvm.call @outside(%10) : (i32) -> i32
    llvm.return %11 : i32
  }
  llvm.func @host_decide(%arg0: i32, %arg1: i32) -> i32 {
    %0 = llvm.mlir.constant(0 : i32) : i32
    %1 = llvm.icmp "ne" %arg0, %0 : i32
    %2 = llvm.call @decide(%1, %arg1) : (i1, i32) -> i32
    llvm.return %2 : i32
  }
}
