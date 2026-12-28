#sparse = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
module {
  func.func @matvec(%arg0: tensor<3x5xf32, #sparse>, %arg1: tensor<5xf32>, %arg2: tensor<3xf32>) -> tensor<3xf32> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %0 = sparse_tensor.values %arg0 : tensor<3x5xf32, #sparse> to memref<?xf32>
    %1 = bufferization.to_memref %arg1 : tensor<5xf32> to memref<5xf32>
    %2 = bufferization.to_memref %arg2 : tensor<3xf32> to memref<3xf32>
    %3 = sparse_tensor.positions %arg0 {level = 1 : index} : tensor<3x5xf32, #sparse> to memref<?xindex>
    %4 = sparse_tensor.coordinates %arg0 {level = 1 : index} : tensor<3x5xf32, #sparse> to memref<?xindex>
    scf.for %arg3 = %c0 to %c3 step %c1 {
      %6 = memref.load %2[%arg3] : memref<3xf32>
      %7 = memref.load %3[%arg3] : memref<?xindex>
      %8 = arith.addi %arg3, %c1 : index
      %9 = memref.load %3[%8] : memref<?xindex>
      %10 = scf.for %arg4 = %7 to %9 step %c1 iter_args(%arg5 = %6) -> (f32) {
        %11 = memref.load %4[%arg4] : memref<?xindex>
        %12 = memref.load %0[%arg4] : memref<?xf32>
        %13 = memref.load %1[%11] : memref<5xf32>
        %14 = arith.mulf %12, %13 : f32
        %15 = arith.addf %arg5, %14 : f32
        scf.yield %15 : f32
      } {"Emitted from" = "linalg.generic"}
      memref.store %10, %2[%arg3] : memref<3xf32>
    } {"Emitted from" = "linalg.generic"}
    %5 = bufferization.to_tensor %2 : memref<3xf32> to tensor<3xf32>
    return %5 : tensor<3xf32>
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
