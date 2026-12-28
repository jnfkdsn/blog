func.func @missing(%x: tensor<3xi32>, %s: tensor<3xi32>) -> tensor<3xi32> {
  %r = linalg.generic {
      indexing_maps = [affine_map<(i,j) -> (j)>, affine_map<(i,j) -> (j)>],
      iterator_types = ["reduction", "parallel"]
    } ins(%x : tensor<3xi32>) outs(%s : tensor<3xi32>) {
    ^bb0(%v: i32, %old: i32):
      %next = arith.addi %v, %old : i32
      linalg.yield %next : i32
    } -> tensor<3xi32>
  return %r : tensor<3xi32>
}
