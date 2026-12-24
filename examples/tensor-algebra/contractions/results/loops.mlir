module {
  memref.global "private" constant @a : memref<2x3xi32> = dense<[[1, 2, 3], [0, 1, 1]]>
  memref.global "private" constant @b : memref<3x2xi32> = dense<[[1, 0], [1, 1], [0, 1]]>
  memref.global "private" constant @w : memref<3xi32> = dense<[2, 3, 5]>
  func.func @main() {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c10_i32 = arith.constant 10 : i32
    %0 = memref.get_global @a : memref<2x3xi32>
    %1 = memref.get_global @b : memref<3x2xi32>
    %2 = memref.get_global @w : memref<3xi32>
    %alloca = memref.alloca() : memref<2x2xi32>
    scf.for %arg0 = %c0 to %c2 step %c1 {
      scf.for %arg1 = %c0 to %c2 step %c1 {
        memref.store %c10_i32, %alloca[%arg0, %arg1] : memref<2x2xi32>
      }
    }
    scf.for %arg0 = %c0 to %c2 step %c1 {
      scf.for %arg1 = %c0 to %c2 step %c1 {
        scf.for %arg2 = %c0 to %c3 step %c1 {
          %3 = memref.load %0[%arg0, %arg2] : memref<2x3xi32>
          %4 = memref.load %1[%arg2, %arg1] : memref<3x2xi32>
          %5 = memref.load %2[%arg2] : memref<3xi32>
          %6 = memref.load %alloca[%arg0, %arg1] : memref<2x2xi32>
          %7 = arith.muli %3, %4 : i32
          %8 = arith.muli %7, %5 : i32
          %9 = arith.addi %6, %8 : i32
          memref.store %9, %alloca[%arg0, %arg1] : memref<2x2xi32>
        }
      }
    }
    scf.for %arg0 = %c0 to %c2 step %c1 {
      scf.for %arg1 = %c0 to %c2 step %c1 {
        %3 = memref.load %alloca[%arg0, %arg1] : memref<2x2xi32>
        vector.print %3 : i32
      }
    }
    return
  }
}
