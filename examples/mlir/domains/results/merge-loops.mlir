#sparse = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
module {
  func.func @sum(%arg0: tensor<6xi32, #sparse>, %arg1: tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = tensor.empty() : tensor<6xi32, #sparse>
    %1 = sparse_tensor.values %arg0 : tensor<6xi32, #sparse> to memref<?xi32>
    %2 = sparse_tensor.values %arg1 : tensor<6xi32, #sparse> to memref<?xi32>
    %3 = sparse_tensor.positions %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %4 = sparse_tensor.coordinates %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %5 = sparse_tensor.positions %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %6 = sparse_tensor.coordinates %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %7 = memref.load %3[%c0] : memref<?xindex>
    %8 = memref.load %3[%c1] : memref<?xindex>
    %9 = memref.load %5[%c0] : memref<?xindex>
    %10 = memref.load %5[%c1] : memref<?xindex>
    %11:3 = scf.while (%arg2 = %7, %arg3 = %9, %arg4 = %0) : (index, index, tensor<6xi32, #sparse>) -> (index, index, tensor<6xi32, #sparse>) {
      %15 = arith.cmpi ult, %arg2, %8 : index
      %16 = arith.cmpi ult, %arg3, %10 : index
      %17 = arith.andi %15, %16 : i1
      scf.condition(%17) %arg2, %arg3, %arg4 : index, index, tensor<6xi32, #sparse>
    } do {
    ^bb0(%arg2: index, %arg3: index, %arg4: tensor<6xi32, #sparse>):
      %15 = memref.load %4[%arg2] : memref<?xindex>
      %16 = memref.load %6[%arg3] : memref<?xindex>
      %17 = arith.cmpi ult, %16, %15 : index
      %18 = arith.select %17, %16, %15 : index
      %19 = arith.cmpi eq, %15, %18 : index
      %20 = arith.cmpi eq, %16, %18 : index
      %21 = arith.andi %19, %20 : i1
      %22 = scf.if %21 -> (tensor<6xi32, #sparse>) {
        %29 = memref.load %1[%arg2] : memref<?xi32>
        %30 = memref.load %2[%arg3] : memref<?xi32>
        %31 = arith.addi %29, %30 : i32
        %inserted = tensor.insert %31 into %arg4[%18] : tensor<6xi32, #sparse>
        scf.yield %inserted : tensor<6xi32, #sparse>
      } else {
        %29 = arith.cmpi eq, %15, %18 : index
        %30 = scf.if %29 -> (tensor<6xi32, #sparse>) {
          %31 = memref.load %1[%arg2] : memref<?xi32>
          %inserted = tensor.insert %31 into %arg4[%18] : tensor<6xi32, #sparse>
          scf.yield %inserted : tensor<6xi32, #sparse>
        } else {
          %31 = arith.cmpi eq, %16, %18 : index
          %32 = scf.if %31 -> (tensor<6xi32, #sparse>) {
            %33 = memref.load %2[%arg3] : memref<?xi32>
            %inserted = tensor.insert %33 into %arg4[%18] : tensor<6xi32, #sparse>
            scf.yield %inserted : tensor<6xi32, #sparse>
          } else {
            scf.yield %arg4 : tensor<6xi32, #sparse>
          }
          scf.yield %32 : tensor<6xi32, #sparse>
        }
        scf.yield %30 : tensor<6xi32, #sparse>
      }
      %23 = arith.cmpi eq, %15, %18 : index
      %24 = arith.addi %arg2, %c1 : index
      %25 = arith.select %23, %24, %arg2 : index
      %26 = arith.cmpi eq, %16, %18 : index
      %27 = arith.addi %arg3, %c1 : index
      %28 = arith.select %26, %27, %arg3 : index
      scf.yield %25, %28, %22 : index, index, tensor<6xi32, #sparse>
    } attributes {"Emitted from" = "linalg.generic"}
    %12 = scf.for %arg2 = %11#0 to %8 step %c1 iter_args(%arg3 = %11#2) -> (tensor<6xi32, #sparse>) {
      %15 = memref.load %4[%arg2] : memref<?xindex>
      %16 = memref.load %1[%arg2] : memref<?xi32>
      %inserted = tensor.insert %16 into %arg3[%15] : tensor<6xi32, #sparse>
      scf.yield %inserted : tensor<6xi32, #sparse>
    } {"Emitted from" = "linalg.generic"}
    %13 = scf.for %arg2 = %11#1 to %10 step %c1 iter_args(%arg3 = %12) -> (tensor<6xi32, #sparse>) {
      %15 = memref.load %6[%arg2] : memref<?xindex>
      %16 = memref.load %2[%arg2] : memref<?xi32>
      %inserted = tensor.insert %16 into %arg3[%15] : tensor<6xi32, #sparse>
      scf.yield %inserted : tensor<6xi32, #sparse>
    } {"Emitted from" = "linalg.generic"}
    %14 = sparse_tensor.load %13 hasInserts : tensor<6xi32, #sparse>
    return %14 : tensor<6xi32, #sparse>
  }
  func.func @product(%arg0: tensor<6xi32, #sparse>, %arg1: tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = tensor.empty() : tensor<6xi32, #sparse>
    %1 = sparse_tensor.values %arg0 : tensor<6xi32, #sparse> to memref<?xi32>
    %2 = sparse_tensor.values %arg1 : tensor<6xi32, #sparse> to memref<?xi32>
    %3 = sparse_tensor.positions %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %4 = sparse_tensor.coordinates %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %5 = sparse_tensor.positions %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %6 = sparse_tensor.coordinates %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %7 = memref.load %3[%c0] : memref<?xindex>
    %8 = memref.load %3[%c1] : memref<?xindex>
    %9 = memref.load %5[%c0] : memref<?xindex>
    %10 = memref.load %5[%c1] : memref<?xindex>
    %11:3 = scf.while (%arg2 = %7, %arg3 = %9, %arg4 = %0) : (index, index, tensor<6xi32, #sparse>) -> (index, index, tensor<6xi32, #sparse>) {
      %13 = arith.cmpi ult, %arg2, %8 : index
      %14 = arith.cmpi ult, %arg3, %10 : index
      %15 = arith.andi %13, %14 : i1
      scf.condition(%15) %arg2, %arg3, %arg4 : index, index, tensor<6xi32, #sparse>
    } do {
    ^bb0(%arg2: index, %arg3: index, %arg4: tensor<6xi32, #sparse>):
      %13 = memref.load %4[%arg2] : memref<?xindex>
      %14 = memref.load %6[%arg3] : memref<?xindex>
      %15 = arith.cmpi ult, %14, %13 : index
      %16 = arith.select %15, %14, %13 : index
      %17 = arith.cmpi eq, %13, %16 : index
      %18 = arith.cmpi eq, %14, %16 : index
      %19 = arith.andi %17, %18 : i1
      %20 = scf.if %19 -> (tensor<6xi32, #sparse>) {
        %27 = memref.load %1[%arg2] : memref<?xi32>
        %28 = memref.load %2[%arg3] : memref<?xi32>
        %29 = arith.muli %27, %28 : i32
        %inserted = tensor.insert %29 into %arg4[%16] : tensor<6xi32, #sparse>
        scf.yield %inserted : tensor<6xi32, #sparse>
      } else {
        scf.yield %arg4 : tensor<6xi32, #sparse>
      }
      %21 = arith.cmpi eq, %13, %16 : index
      %22 = arith.addi %arg2, %c1 : index
      %23 = arith.select %21, %22, %arg2 : index
      %24 = arith.cmpi eq, %14, %16 : index
      %25 = arith.addi %arg3, %c1 : index
      %26 = arith.select %24, %25, %arg3 : index
      scf.yield %23, %26, %20 : index, index, tensor<6xi32, #sparse>
    } attributes {"Emitted from" = "linalg.generic"}
    %12 = sparse_tensor.load %11#2 hasInserts : tensor<6xi32, #sparse>
    return %12 : tensor<6xi32, #sparse>
  }
  func.func @main() {
    %cst = arith.constant dense<[2, 0, 3, 0, 4, 0]> : tensor<6xi32>
    %cst_0 = arith.constant dense<[0, 5, -3, 0, 6, 7]> : tensor<6xi32>
    %0 = sparse_tensor.convert %cst : tensor<6xi32> to tensor<6xi32, #sparse>
    %1 = sparse_tensor.convert %cst_0 : tensor<6xi32> to tensor<6xi32, #sparse>
    %2 = call @sum(%0, %1) : (tensor<6xi32, #sparse>, tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse>
    %3 = call @product(%0, %1) : (tensor<6xi32, #sparse>, tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse>
    sparse_tensor.print %2 : tensor<6xi32, #sparse>
    sparse_tensor.print %3 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %0 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %1 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %2 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %3 : tensor<6xi32, #sparse>
    return
  }
}
