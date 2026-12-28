#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @compose(%arg0: tensor<3x5xi32>) -> tensor<3x5xi32> {
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<3x5xi32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<3x5xi32>) outs(%0 : tensor<3x5xi32>) {
    ^bb0(%in: i32, %out: i32):
      %2 = arith.addi %in, %c1_i32 : i32
      %3 = arith.muli %2, %2 : i32
      linalg.yield %3 : i32
    } -> tensor<3x5xi32>
    return %1 : tensor<3x5xi32>
  }
}
