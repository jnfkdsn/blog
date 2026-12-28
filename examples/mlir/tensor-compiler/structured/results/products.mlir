#map = affine_map<(d0, d1, d2) -> (d2, d0)>
#map1 = affine_map<(d0, d1, d2) -> (d1, d2)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @a_b(%arg0: tensor<2x4xi32>, %arg1: tensor<4x3xi32>, %arg2: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %0 = linalg.matmul ins(%arg0, %arg1 : tensor<2x4xi32>, tensor<4x3xi32>) outs(%arg2 : tensor<2x3xi32>) -> tensor<2x3xi32>
    return %0 : tensor<2x3xi32>
  }
  func.func @at_b(%arg0: tensor<4x2xi32>, %arg1: tensor<4x3xi32>, %arg2: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %0 = linalg.matmul_transpose_a ins(%arg0, %arg1 : tensor<4x2xi32>, tensor<4x3xi32>) outs(%arg2 : tensor<2x3xi32>) -> tensor<2x3xi32>
    return %0 : tensor<2x3xi32>
  }
  func.func @a_bt(%arg0: tensor<2x4xi32>, %arg1: tensor<3x4xi32>, %arg2: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %0 = linalg.matmul_transpose_b ins(%arg0, %arg1 : tensor<2x4xi32>, tensor<3x4xi32>) outs(%arg2 : tensor<2x3xi32>) -> tensor<2x3xi32>
    return %0 : tensor<2x3xi32>
  }
  func.func @at_bt(%arg0: tensor<4x2xi32>, %arg1: tensor<3x4xi32>, %arg2: tensor<2x3xi32>) -> tensor<2x3xi32> {
    %0 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %arg1 : tensor<4x2xi32>, tensor<3x4xi32>) outs(%arg2 : tensor<2x3xi32>) {
    ^bb0(%in: i32, %in_0: i32, %out: i32):
      %1 = arith.muli %in, %in_0 : i32
      %2 = arith.addi %out, %1 : i32
      linalg.yield %2 : i32
    } -> tensor<2x3xi32>
    return %0 : tensor<2x3xi32>
  }
}
