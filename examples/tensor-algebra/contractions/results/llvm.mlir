module {
  llvm.func @printNewline()
  llvm.func @printI64(i64)
  llvm.mlir.global private constant @a(dense<[[1, 2, 3], [0, 1, 1]]> : tensor<2x3xi32>) {addr_space = 0 : i32} : !llvm.array<2 x array<3 x i32>>
  llvm.mlir.global private constant @b(dense<[[1, 0], [1, 1], [0, 1]]> : tensor<3x2xi32>) {addr_space = 0 : i32} : !llvm.array<3 x array<2 x i32>>
  llvm.mlir.global private constant @w(dense<[2, 3, 5]> : tensor<3xi32>) {addr_space = 0 : i32} : !llvm.array<3 x i32>
  llvm.func @main() {
    %0 = llvm.mlir.constant(3 : index) : i64
    %1 = llvm.mlir.constant(2 : index) : i64
    %2 = llvm.mlir.constant(1 : index) : i64
    %3 = llvm.mlir.constant(0 : index) : i64
    %4 = llvm.mlir.constant(10 : i32) : i32
    %5 = llvm.mlir.constant(2 : index) : i64
    %6 = llvm.mlir.constant(3 : index) : i64
    %7 = llvm.mlir.constant(1 : index) : i64
    %8 = llvm.mlir.constant(6 : index) : i64
    %9 = llvm.mlir.zero : !llvm.ptr
    %10 = llvm.getelementptr %9[%8] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %11 = llvm.ptrtoint %10 : !llvm.ptr to i64
    %12 = llvm.mlir.addressof @a : !llvm.ptr
    %13 = llvm.getelementptr %12[0, 0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x array<3 x i32>>
    %14 = llvm.mlir.constant(3735928559 : index) : i64
    %15 = llvm.inttoptr %14 : i64 to !llvm.ptr
    %16 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %17 = llvm.insertvalue %15, %16[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %18 = llvm.insertvalue %13, %17[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %19 = llvm.mlir.constant(0 : index) : i64
    %20 = llvm.insertvalue %19, %18[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %21 = llvm.insertvalue %5, %20[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %22 = llvm.insertvalue %6, %21[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %23 = llvm.insertvalue %6, %22[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %24 = llvm.insertvalue %7, %23[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %25 = llvm.mlir.constant(3 : index) : i64
    %26 = llvm.mlir.constant(2 : index) : i64
    %27 = llvm.mlir.constant(1 : index) : i64
    %28 = llvm.mlir.constant(6 : index) : i64
    %29 = llvm.mlir.zero : !llvm.ptr
    %30 = llvm.getelementptr %29[%28] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %31 = llvm.ptrtoint %30 : !llvm.ptr to i64
    %32 = llvm.mlir.addressof @b : !llvm.ptr
    %33 = llvm.getelementptr %32[0, 0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x array<2 x i32>>
    %34 = llvm.mlir.constant(3735928559 : index) : i64
    %35 = llvm.inttoptr %34 : i64 to !llvm.ptr
    %36 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %37 = llvm.insertvalue %35, %36[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %38 = llvm.insertvalue %33, %37[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %39 = llvm.mlir.constant(0 : index) : i64
    %40 = llvm.insertvalue %39, %38[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %41 = llvm.insertvalue %25, %40[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %42 = llvm.insertvalue %26, %41[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %43 = llvm.insertvalue %26, %42[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %44 = llvm.insertvalue %27, %43[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %45 = llvm.mlir.constant(3 : index) : i64
    %46 = llvm.mlir.constant(1 : index) : i64
    %47 = llvm.mlir.zero : !llvm.ptr
    %48 = llvm.getelementptr %47[%45] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %49 = llvm.ptrtoint %48 : !llvm.ptr to i64
    %50 = llvm.mlir.addressof @w : !llvm.ptr
    %51 = llvm.getelementptr %50[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<3 x i32>
    %52 = llvm.mlir.constant(3735928559 : index) : i64
    %53 = llvm.inttoptr %52 : i64 to !llvm.ptr
    %54 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %55 = llvm.insertvalue %53, %54[0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %56 = llvm.insertvalue %51, %55[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %57 = llvm.mlir.constant(0 : index) : i64
    %58 = llvm.insertvalue %57, %56[2] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %59 = llvm.insertvalue %45, %58[3, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %60 = llvm.insertvalue %46, %59[4, 0] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %61 = llvm.mlir.constant(2 : index) : i64
    %62 = llvm.mlir.constant(2 : index) : i64
    %63 = llvm.mlir.constant(1 : index) : i64
    %64 = llvm.mlir.constant(4 : index) : i64
    %65 = llvm.alloca %64 x i32 : (i64) -> !llvm.ptr
    %66 = llvm.mlir.undef : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %67 = llvm.insertvalue %65, %66[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %68 = llvm.insertvalue %65, %67[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %69 = llvm.mlir.constant(0 : index) : i64
    %70 = llvm.insertvalue %69, %68[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %71 = llvm.insertvalue %61, %70[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %72 = llvm.insertvalue %62, %71[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %73 = llvm.insertvalue %62, %72[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %74 = llvm.insertvalue %63, %73[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    llvm.br ^bb1(%3 : i64)
  ^bb1(%75: i64):  // 2 preds: ^bb0, ^bb5
    %76 = llvm.icmp "slt" %75, %1 : i64
    llvm.cond_br %76, ^bb2, ^bb6
  ^bb2:  // pred: ^bb1
    llvm.br ^bb3(%3 : i64)
  ^bb3(%77: i64):  // 2 preds: ^bb2, ^bb4
    %78 = llvm.icmp "slt" %77, %1 : i64
    llvm.cond_br %78, ^bb4, ^bb5
  ^bb4:  // pred: ^bb3
    %79 = llvm.extractvalue %74[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %80 = llvm.mlir.constant(2 : index) : i64
    %81 = llvm.mul %75, %80 : i64
    %82 = llvm.add %81, %77 : i64
    %83 = llvm.getelementptr %79[%82] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %4, %83 : i32, !llvm.ptr
    %84 = llvm.add %77, %2 : i64
    llvm.br ^bb3(%84 : i64)
  ^bb5:  // pred: ^bb3
    %85 = llvm.add %75, %2 : i64
    llvm.br ^bb1(%85 : i64)
  ^bb6:  // pred: ^bb1
    llvm.br ^bb7(%3 : i64)
  ^bb7(%86: i64):  // 2 preds: ^bb6, ^bb14
    %87 = llvm.icmp "slt" %86, %1 : i64
    llvm.cond_br %87, ^bb8, ^bb15
  ^bb8:  // pred: ^bb7
    llvm.br ^bb9(%3 : i64)
  ^bb9(%88: i64):  // 2 preds: ^bb8, ^bb13
    %89 = llvm.icmp "slt" %88, %1 : i64
    llvm.cond_br %89, ^bb10, ^bb14
  ^bb10:  // pred: ^bb9
    llvm.br ^bb11(%3 : i64)
  ^bb11(%90: i64):  // 2 preds: ^bb10, ^bb12
    %91 = llvm.icmp "slt" %90, %0 : i64
    llvm.cond_br %91, ^bb12, ^bb13
  ^bb12:  // pred: ^bb11
    %92 = llvm.extractvalue %24[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %93 = llvm.mlir.constant(3 : index) : i64
    %94 = llvm.mul %86, %93 : i64
    %95 = llvm.add %94, %90 : i64
    %96 = llvm.getelementptr %92[%95] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %97 = llvm.load %96 : !llvm.ptr -> i32
    %98 = llvm.extractvalue %44[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %99 = llvm.mlir.constant(2 : index) : i64
    %100 = llvm.mul %90, %99 : i64
    %101 = llvm.add %100, %88 : i64
    %102 = llvm.getelementptr %98[%101] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %103 = llvm.load %102 : !llvm.ptr -> i32
    %104 = llvm.extractvalue %60[1] : !llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>
    %105 = llvm.getelementptr %104[%90] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %106 = llvm.load %105 : !llvm.ptr -> i32
    %107 = llvm.extractvalue %74[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %108 = llvm.mlir.constant(2 : index) : i64
    %109 = llvm.mul %86, %108 : i64
    %110 = llvm.add %109, %88 : i64
    %111 = llvm.getelementptr %107[%110] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %112 = llvm.load %111 : !llvm.ptr -> i32
    %113 = llvm.mul %97, %103 : i32
    %114 = llvm.mul %113, %106 : i32
    %115 = llvm.add %112, %114 : i32
    %116 = llvm.extractvalue %74[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %117 = llvm.mlir.constant(2 : index) : i64
    %118 = llvm.mul %86, %117 : i64
    %119 = llvm.add %118, %88 : i64
    %120 = llvm.getelementptr %116[%119] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    llvm.store %115, %120 : i32, !llvm.ptr
    %121 = llvm.add %90, %2 : i64
    llvm.br ^bb11(%121 : i64)
  ^bb13:  // pred: ^bb11
    %122 = llvm.add %88, %2 : i64
    llvm.br ^bb9(%122 : i64)
  ^bb14:  // pred: ^bb9
    %123 = llvm.add %86, %2 : i64
    llvm.br ^bb7(%123 : i64)
  ^bb15:  // pred: ^bb7
    llvm.br ^bb16(%3 : i64)
  ^bb16(%124: i64):  // 2 preds: ^bb15, ^bb20
    %125 = llvm.icmp "slt" %124, %1 : i64
    llvm.cond_br %125, ^bb17, ^bb21
  ^bb17:  // pred: ^bb16
    llvm.br ^bb18(%3 : i64)
  ^bb18(%126: i64):  // 2 preds: ^bb17, ^bb19
    %127 = llvm.icmp "slt" %126, %1 : i64
    llvm.cond_br %127, ^bb19, ^bb20
  ^bb19:  // pred: ^bb18
    %128 = llvm.extractvalue %74[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %129 = llvm.mlir.constant(2 : index) : i64
    %130 = llvm.mul %124, %129 : i64
    %131 = llvm.add %130, %126 : i64
    %132 = llvm.getelementptr %128[%131] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %133 = llvm.load %132 : !llvm.ptr -> i32
    %134 = llvm.sext %133 : i32 to i64
    llvm.call @printI64(%134) : (i64) -> ()
    llvm.call @printNewline() : () -> ()
    %135 = llvm.add %126, %2 : i64
    llvm.br ^bb18(%135 : i64)
  ^bb20:  // pred: ^bb18
    %136 = llvm.add %124, %2 : i64
    llvm.br ^bb16(%136 : i64)
  ^bb21:  // pred: ^bb16
    llvm.return
  }
}
