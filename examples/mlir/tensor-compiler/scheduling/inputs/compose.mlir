#id = affine_map<(i,j) -> (i,j)>
func.func @compose(%x: tensor<3x5xi32>) -> tensor<3x5xi32> {
  %a = tensor.empty() : tensor<3x5xi32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%x : tensor<3x5xi32>) outs(%a : tensor<3x5xi32>) {
    ^bb0(%v: i32, %unused: i32):
      %one = arith.constant 1 : i32
      %r = arith.addi %v, %one : i32
      linalg.yield %r : i32
  } -> tensor<3x5xi32>
  %b = tensor.empty() : tensor<3x5xi32>
  %z = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%p : tensor<3x5xi32>) outs(%b : tensor<3x5xi32>) {
    ^bb0(%v: i32, %unused: i32):
      %s = arith.muli %v, %v : i32
      linalg.yield %s : i32
  } -> tensor<3x5xi32>
  return %z : tensor<3x5xi32>
}
