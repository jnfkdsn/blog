#sparse = #sparse_tensor.encoding<{ map = (d0) -> (d0 : compressed) }>
module {
  func.func @nested(%arg0: tensor<6xi32, #sparse>, %arg1: tensor<6xi32, #sparse>, %arg2: tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %0 = tensor.empty() : tensor<6xi32, #sparse>
    %1 = sparse_tensor.values %arg0 : tensor<6xi32, #sparse> to memref<?xi32>
    %2 = sparse_tensor.values %arg1 : tensor<6xi32, #sparse> to memref<?xi32>
    %3 = sparse_tensor.values %arg2 : tensor<6xi32, #sparse> to memref<?xi32>
    %4 = sparse_tensor.positions %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %5 = sparse_tensor.coordinates %arg0 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %6 = sparse_tensor.positions %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %7 = sparse_tensor.coordinates %arg1 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %8 = sparse_tensor.positions %arg2 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %9 = sparse_tensor.coordinates %arg2 {level = 0 : index} : tensor<6xi32, #sparse> to memref<?xindex>
    %10 = memref.load %4[%c0] : memref<?xindex>
    %11 = memref.load %4[%c1] : memref<?xindex>
    %12 = memref.load %6[%c0] : memref<?xindex>
    %13 = memref.load %6[%c1] : memref<?xindex>
    %14 = memref.load %8[%c0] : memref<?xindex>
    %15 = memref.load %8[%c1] : memref<?xindex>
    %16:4 = scf.while (%arg3 = %10, %arg4 = %12, %arg5 = %14, %arg6 = %0) : (index, index, index, tensor<6xi32, #sparse>) -> (index, index, index, tensor<6xi32, #sparse>) {
      %20 = arith.cmpi ult, %arg3, %11 : index
      %21 = arith.cmpi ult, %arg4, %13 : index
      %22 = arith.andi %20, %21 : i1
      %23 = arith.cmpi ult, %arg5, %15 : index
      %24 = arith.andi %22, %23 : i1
      scf.condition(%24) %arg3, %arg4, %arg5, %arg6 : index, index, index, tensor<6xi32, #sparse>
    } do {
    ^bb0(%arg3: index, %arg4: index, %arg5: index, %arg6: tensor<6xi32, #sparse>):
      %20 = memref.load %5[%arg3] : memref<?xindex>
      %21 = memref.load %7[%arg4] : memref<?xindex>
      %22 = memref.load %9[%arg5] : memref<?xindex>
      %23 = arith.cmpi ult, %21, %20 : index
      %24 = arith.select %23, %21, %20 : index
      %25 = arith.cmpi ult, %22, %24 : index
      %26 = arith.select %25, %22, %24 : index
      %27 = arith.cmpi eq, %20, %26 : index
      %28 = arith.cmpi eq, %21, %26 : index
      %29 = arith.andi %27, %28 : i1
      %30 = arith.cmpi eq, %22, %26 : index
      %31 = arith.andi %29, %30 : i1
      %32 = scf.if %31 -> (tensor<6xi32, #sparse>) {
        %42 = memref.load %1[%arg3] : memref<?xi32>
        %43 = memref.load %2[%arg4] : memref<?xi32>
        %44 = arith.addi %42, %43 : i32
        %45 = memref.load %3[%arg5] : memref<?xi32>
        %46 = arith.muli %44, %45 : i32
        %inserted = tensor.insert %46 into %arg6[%26] : tensor<6xi32, #sparse>
        scf.yield %inserted : tensor<6xi32, #sparse>
      } else {
        %42 = arith.cmpi eq, %20, %26 : index
        %43 = arith.cmpi eq, %22, %26 : index
        %44 = arith.andi %42, %43 : i1
        %45 = scf.if %44 -> (tensor<6xi32, #sparse>) {
          %46 = memref.load %1[%arg3] : memref<?xi32>
          %47 = memref.load %3[%arg5] : memref<?xi32>
          %48 = arith.muli %46, %47 : i32
          %inserted = tensor.insert %48 into %arg6[%26] : tensor<6xi32, #sparse>
          scf.yield %inserted : tensor<6xi32, #sparse>
        } else {
          %46 = arith.cmpi eq, %21, %26 : index
          %47 = arith.cmpi eq, %22, %26 : index
          %48 = arith.andi %46, %47 : i1
          %49 = scf.if %48 -> (tensor<6xi32, #sparse>) {
            %50 = memref.load %2[%arg4] : memref<?xi32>
            %51 = memref.load %3[%arg5] : memref<?xi32>
            %52 = arith.muli %50, %51 : i32
            %inserted = tensor.insert %52 into %arg6[%26] : tensor<6xi32, #sparse>
            scf.yield %inserted : tensor<6xi32, #sparse>
          } else {
            scf.yield %arg6 : tensor<6xi32, #sparse>
          }
          scf.yield %49 : tensor<6xi32, #sparse>
        }
        scf.yield %45 : tensor<6xi32, #sparse>
      }
      %33 = arith.cmpi eq, %20, %26 : index
      %34 = arith.addi %arg3, %c1 : index
      %35 = arith.select %33, %34, %arg3 : index
      %36 = arith.cmpi eq, %21, %26 : index
      %37 = arith.addi %arg4, %c1 : index
      %38 = arith.select %36, %37, %arg4 : index
      %39 = arith.cmpi eq, %22, %26 : index
      %40 = arith.addi %arg5, %c1 : index
      %41 = arith.select %39, %40, %arg5 : index
      scf.yield %35, %38, %41, %32 : index, index, index, tensor<6xi32, #sparse>
    } attributes {"Emitted from" = "linalg.generic"}
    %17:3 = scf.while (%arg3 = %16#0, %arg4 = %16#2, %arg5 = %16#3) : (index, index, tensor<6xi32, #sparse>) -> (index, index, tensor<6xi32, #sparse>) {
      %20 = arith.cmpi ult, %arg3, %11 : index
      %21 = arith.cmpi ult, %arg4, %15 : index
      %22 = arith.andi %20, %21 : i1
      scf.condition(%22) %arg3, %arg4, %arg5 : index, index, tensor<6xi32, #sparse>
    } do {
    ^bb0(%arg3: index, %arg4: index, %arg5: tensor<6xi32, #sparse>):
      %20 = memref.load %5[%arg3] : memref<?xindex>
      %21 = memref.load %9[%arg4] : memref<?xindex>
      %22 = arith.cmpi ult, %21, %20 : index
      %23 = arith.select %22, %21, %20 : index
      %24 = arith.cmpi eq, %20, %23 : index
      %25 = arith.cmpi eq, %21, %23 : index
      %26 = arith.andi %24, %25 : i1
      %27 = scf.if %26 -> (tensor<6xi32, #sparse>) {
        %34 = memref.load %1[%arg3] : memref<?xi32>
        %35 = memref.load %3[%arg4] : memref<?xi32>
        %36 = arith.muli %34, %35 : i32
        %inserted = tensor.insert %36 into %arg5[%23] : tensor<6xi32, #sparse>
        scf.yield %inserted : tensor<6xi32, #sparse>
      } else {
        scf.yield %arg5 : tensor<6xi32, #sparse>
      }
      %28 = arith.cmpi eq, %20, %23 : index
      %29 = arith.addi %arg3, %c1 : index
      %30 = arith.select %28, %29, %arg3 : index
      %31 = arith.cmpi eq, %21, %23 : index
      %32 = arith.addi %arg4, %c1 : index
      %33 = arith.select %31, %32, %arg4 : index
      scf.yield %30, %33, %27 : index, index, tensor<6xi32, #sparse>
    } attributes {"Emitted from" = "linalg.generic"}
    %18:3 = scf.while (%arg3 = %16#1, %arg4 = %17#1, %arg5 = %17#2) : (index, index, tensor<6xi32, #sparse>) -> (index, index, tensor<6xi32, #sparse>) {
      %20 = arith.cmpi ult, %arg3, %13 : index
      %21 = arith.cmpi ult, %arg4, %15 : index
      %22 = arith.andi %20, %21 : i1
      scf.condition(%22) %arg3, %arg4, %arg5 : index, index, tensor<6xi32, #sparse>
    } do {
    ^bb0(%arg3: index, %arg4: index, %arg5: tensor<6xi32, #sparse>):
      %20 = memref.load %7[%arg3] : memref<?xindex>
      %21 = memref.load %9[%arg4] : memref<?xindex>
      %22 = arith.cmpi ult, %21, %20 : index
      %23 = arith.select %22, %21, %20 : index
      %24 = arith.cmpi eq, %20, %23 : index
      %25 = arith.cmpi eq, %21, %23 : index
      %26 = arith.andi %24, %25 : i1
      %27 = scf.if %26 -> (tensor<6xi32, #sparse>) {
        %34 = memref.load %2[%arg3] : memref<?xi32>
        %35 = memref.load %3[%arg4] : memref<?xi32>
        %36 = arith.muli %34, %35 : i32
        %inserted = tensor.insert %36 into %arg5[%23] : tensor<6xi32, #sparse>
        scf.yield %inserted : tensor<6xi32, #sparse>
      } else {
        scf.yield %arg5 : tensor<6xi32, #sparse>
      }
      %28 = arith.cmpi eq, %20, %23 : index
      %29 = arith.addi %arg3, %c1 : index
      %30 = arith.select %28, %29, %arg3 : index
      %31 = arith.cmpi eq, %21, %23 : index
      %32 = arith.addi %arg4, %c1 : index
      %33 = arith.select %31, %32, %arg4 : index
      scf.yield %30, %33, %27 : index, index, tensor<6xi32, #sparse>
    } attributes {"Emitted from" = "linalg.generic"}
    %19 = sparse_tensor.load %18#2 hasInserts : tensor<6xi32, #sparse>
    return %19 : tensor<6xi32, #sparse>
  }
  func.func @main() {
    %cst = arith.constant dense<[2, 0, 3, 0, 4, 0]> : tensor<6xi32>
    %cst_0 = arith.constant dense<[0, 5, -3, 0, 6, 7]> : tensor<6xi32>
    %cst_1 = arith.constant dense<[3, 0, 2, 2, 0, 3]> : tensor<6xi32>
    %0 = sparse_tensor.convert %cst : tensor<6xi32> to tensor<6xi32, #sparse>
    %1 = sparse_tensor.convert %cst_0 : tensor<6xi32> to tensor<6xi32, #sparse>
    %2 = sparse_tensor.convert %cst_1 : tensor<6xi32> to tensor<6xi32, #sparse>
    %3 = call @nested(%0, %1, %2) : (tensor<6xi32, #sparse>, tensor<6xi32, #sparse>, tensor<6xi32, #sparse>) -> tensor<6xi32, #sparse>
    sparse_tensor.print %3 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %0 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %1 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %2 : tensor<6xi32, #sparse>
    bufferization.dealloc_tensor %3 : tensor<6xi32, #sparse>
    return
  }
}
