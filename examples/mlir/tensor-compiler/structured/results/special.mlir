#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1, d0)>
#map2 = affine_map<(d0, d1) -> (d1)>
module {
  func.func @stamp(%arg0: tensor<3xi32>, %arg1: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %broadcasted = linalg.broadcast ins(%arg0 : tensor<3xi32>) outs(%arg1 : tensor<2x3xi32>) dimensions = [0]
    return %broadcasted : tensor<2x3xi32>
  }
  func.func @transpose(%arg0: tensor<2x3xi32>, %arg1: tensor<3x2xi32>) -> tensor<3x2xi32> {
    %0 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<2x3xi32>) outs(%arg1 : tensor<3x2xi32>) {
    ^bb0(%in: i32, %out: i32):
      linalg.yield %in : i32
    } -> tensor<3x2xi32>
    return %0 : tensor<3x2xi32>
  }
  func.func @sum(%arg0: tensor<2x3xi32>, %arg1: tensor<3xi32>) -> tensor<3xi32> {
    %0 = linalg.generic {indexing_maps = [#map, #map2], iterator_types = ["reduction", "parallel"]} ins(%arg0 : tensor<2x3xi32>) outs(%arg1 : tensor<3xi32>) {
    ^bb0(%in: i32, %out: i32):
      %1 = arith.addi %out, %in : i32
      linalg.yield %1 : i32
    } -> tensor<3xi32>
    return %0 : tensor<3xi32>
  }
  func.func @dot(%arg0: tensor<2x2xi32>, %arg1: tensor<2x3xi32>, %arg2: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x2xi32>, tensor<2x3xi32>) outs(%arg2 : tensor<2x3xi32>) -> tensor<2x3xi32>
    return %0 : tensor<2x3xi32>
  }
}
