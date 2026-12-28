#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @encode(%arg0: f32) -> i8 {
    %cst = arith.constant 1.280000e+02 : f32
    %cst_0 = arith.constant 2.500000e-01 : f32
    %0 = arith.divf %arg0, %cst_0 : f32
    %1 = arith.addf %0, %cst : f32
    %2 = arith.fptoui %1 : f32 to i8
    return %2 : i8
  }
  func.func @bits(%arg0: i8) -> i8 {
    return %arg0 : i8
  }
  func.func @decode(%arg0: i8) -> f32 {
    %cst = arith.constant 1.280000e+02 : f32
    %cst_0 = arith.constant 2.500000e-01 : f32
    %0 = arith.uitofp %arg0 : i8 to f32
    %1 = arith.subf %0, %cst : f32
    %2 = arith.mulf %1, %cst_0 : f32
    return %2 : f32
  }
  func.func @read_columns(%arg0: tensor<2x3xi8>) -> tensor<2x3xf32> {
    %cst = arith.constant dense<[-128, 120, 100]> : tensor<3xi8>
    %cst_0 = arith.constant dense<[2.500000e-01, 5.000000e-01, 1.250000e-01]> : tensor<3xf32>
    %0 = tensor.empty() : tensor<2x3xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map1, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0, %cst_0, %cst : tensor<2x3xi8>, tensor<3xf32>, tensor<3xi8>) outs(%0 : tensor<2x3xf32>) {
    ^bb0(%in: i8, %in_1: f32, %in_2: i8, %out: f32):
      %2 = arith.uitofp %in : i8 to f32
      %3 = arith.uitofp %in_2 : i8 to f32
      %4 = arith.subf %2, %3 : f32
      %5 = arith.mulf %4, %in_1 : f32
      linalg.yield %5 : f32
    } -> tensor<2x3xf32>
    return %1 : tensor<2x3xf32>
  }
}
