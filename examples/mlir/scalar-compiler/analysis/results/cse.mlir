module {
  func.func private @touch(memref<2xi32>)
  func.func @same(%arg0: memref<2xi32>, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    memref.store %arg1, %arg0[%c0] : memref<2xi32>
    %1 = memref.load %arg0[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
  func.func @other_index(%arg0: memref<2xi32>, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    memref.store %arg1, %arg0[%c1] : memref<2xi32>
    %1 = memref.load %arg0[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
  func.func @args(%arg0: memref<2xi32>, %arg1: memref<2xi32>, %arg2: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    memref.store %arg2, %arg1[%c0] : memref<2xi32>
    %1 = memref.load %arg0[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
  func.func @fresh(%arg0: i32, %arg1: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %alloca = memref.alloca() : memref<2xi32>
    %alloca_0 = memref.alloca() : memref<2xi32>
    memref.store %arg0, %alloca[%c0] : memref<2xi32>
    %0 = memref.load %alloca[%c0] : memref<2xi32>
    memref.store %arg1, %alloca_0[%c0] : memref<2xi32>
    %1 = memref.load %alloca[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
  func.func @quiet(%arg0: memref<2xi32>) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    %1 = arith.addi %0, %0 : i32
    %2 = arith.addi %1, %0 : i32
    return %2 : i32
  }
  func.func @nested(%arg0: memref<2xi32>, %arg1: i32, %arg2: i1) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    scf.if %arg2 {
      memref.store %arg1, %arg0[%c0] : memref<2xi32>
    }
    %1 = memref.load %arg0[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
  func.func @call(%arg0: memref<2xi32>) -> i32 {
    %c0 = arith.constant 0 : index
    %0 = memref.load %arg0[%c0] : memref<2xi32>
    call @touch(%arg0) : (memref<2xi32>) -> ()
    %1 = memref.load %arg0[%c0] : memref<2xi32>
    %2 = arith.addi %0, %1 : i32
    return %2 : i32
  }
}
