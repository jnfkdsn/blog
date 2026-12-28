module {
  func.func @step(%arg0: memref<2x2xf32>) -> memref<2x2xf32> {
    %0 = bufferization.to_tensor %arg0 : memref<2x2xf32> to tensor<2x2xf32>
    %1 = my.add_one %0 : tensor<2x2xf32>
    %2 = bufferization.to_memref %1 : tensor<2x2xf32> to memref<2x2xf32>
    return %2 : memref<2x2xf32>
  }
  func.func @witness(%arg0: memref<2x2xf32>) -> (memref<2x2xf32>, f32) {
    %0 = bufferization.to_tensor %arg0 : memref<2x2xf32> to tensor<2x2xf32>
    %c0 = arith.constant 0 : index
    %1 = my.add_one %0 : tensor<2x2xf32>
    %2 = memref.load %arg0[%c0, %c0] : memref<2x2xf32>
    %3 = bufferization.to_memref %1 : tensor<2x2xf32> to memref<2x2xf32>
    return %3, %2 : memref<2x2xf32>, f32
  }
  func.func @fork(%arg0: memref<2x2xf32>, %arg1: f32) -> (memref<2x2xf32>, memref<2x2xf32>) {
    %0 = bufferization.to_tensor %arg0 : memref<2x2xf32> to tensor<2x2xf32>
    %1 = my.add_one %0 : tensor<2x2xf32>
    linalg.fill ins(%arg1 : f32) outs(%arg0 : memref<2x2xf32>)
    %2 = bufferization.to_memref %1 : tensor<2x2xf32> to memref<2x2xf32>
    return %2, %arg0 : memref<2x2xf32>, memref<2x2xf32>
  }
}
