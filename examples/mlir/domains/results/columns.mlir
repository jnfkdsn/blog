#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
#map2 = affine_map<(d0, d1) -> (d1)>
#sparse = #sparse_tensor.encoding<{ map = (d0, d1) -> (d1 : dense, d0 : compressed) }>
#sparse1 = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
module {
  func.func @matvec(%arg0: tensor<3x5xf32, #sparse>, %arg1: tensor<5xf32>, %arg2: tensor<3xf32>) -> tensor<3xf32> {
    %0 = sparse_tensor.reinterpret_map %arg0 : tensor<3x5xf32, #sparse> to tensor<5x3xf32, #sparse1>
    %1 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["reduction", "parallel"]} ins(%0, %arg1 : tensor<5x3xf32, #sparse1>, tensor<5xf32>) outs(%arg2 : tensor<3xf32>) attrs =  {sorted = true} {
    ^bb0(%in: f32, %in_0: f32, %out: f32):
      %2 = arith.mulf %in, %in_0 : f32
      %3 = arith.addf %out, %2 : f32
      linalg.yield %3 : f32
    } -> tensor<3xf32>
    return %1 : tensor<3xf32>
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
