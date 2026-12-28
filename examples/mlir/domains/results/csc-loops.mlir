#sparse = #sparse_tensor.encoding<{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }>
#sparse1 = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
module {
  func.func @matvec(%arg0: tensor<3x5xf32, #sparse>, %arg1: tensor<5xf32>, %arg2: tensor<3xf32>) -> tensor<3xf32> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %0 = sparse_tensor.reinterpret_map %arg0 : tensor<3x5xf32, #sparse> to tensor<5x3xf32, #sparse1>
    %1 = sparse_tensor.values %0 : tensor<5x3xf32, #sparse1> to memref<?xf32>
    %2 = bufferization.to_memref %arg1 : tensor<5xf32> to memref<5xf32>
    %3 = bufferization.to_memref %arg2 : tensor<3xf32> to memref<3xf32>
    %4 = sparse_tensor.positions %0 {level = 1 : index} : tensor<5x3xf32, #sparse1> to memref<?xindex>
    %5 = sparse_tensor.coordinates %0 {level = 1 : index} : tensor<5x3xf32, #sparse1> to memref<?xindex>
    scf.for %arg3 = %c0 to %c5 step %c1 {
      %7 = memref.load %2[%arg3] : memref<5xf32>
      %8 = memref.load %4[%arg3] : memref<?xindex>
      %9 = arith.addi %arg3, %c1 : index
      %10 = memref.load %4[%9] : memref<?xindex>
      scf.for %arg4 = %8 to %10 step %c1 {
        %11 = memref.load %5[%arg4] : memref<?xindex>
        %12 = memref.load %3[%11] : memref<3xf32>
        %13 = memref.load %1[%arg4] : memref<?xf32>
        %14 = arith.mulf %13, %7 : f32
        %15 = arith.addf %12, %14 : f32
        memref.store %15, %3[%11] : memref<3xf32>
      } {"Emitted from" = "linalg.generic"}
    } {"Emitted from" = "linalg.generic"}
    %6 = bufferization.to_tensor %3 : memref<3xf32> to tensor<3xf32>
    return %6 : tensor<3xf32>
  }
  func.func @main() {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant dense<[[2.000000e+00, 0.000000e+00, 0.000000e+00, -1.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00], [0.000000e+00, 4.000000e+00, 0.000000e+00, 0.000000e+00, 0.000000e+00]]> : tensor<3x5xf32>
    %cst_1 = arith.constant dense<[3.000000e+00, 5.000000e+00, 7.000000e+00, 1.100000e+01, 1.300000e+01]> : tensor<5xf32>
    %cst_2 = arith.constant dense<[1.000000e+00, 7.000000e+00, -2.000000e+00]> : tensor<3xf32>
    %0 = sparse_tensor.convert %cst_0 : tensor<3x5xf32> to tensor<3x5xf32, #sparse>
    sparse_tensor.print %0 : tensor<3x5xf32, #sparse>
    %1 = call @matvec(%0, %cst_1, %cst_2) : (tensor<3x5xf32, #sparse>, tensor<5xf32>, tensor<3xf32>) -> tensor<3xf32>
    %2 = vector.transfer_read %1[%c0], %cst {in_bounds = [true]} : tensor<3xf32>, vector<3xf32>
    vector.print %2 : vector<3xf32>
    bufferization.dealloc_tensor %0 : tensor<3x5xf32, #sparse>
    return
  }
}
