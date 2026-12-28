#id = affine_map<(i,j) -> (i,j)>
func.func @chain(%x: tensor<3x5xf32> {bufferization.writable = false}) -> tensor<3x5xf32> {
  %a = my.add_one %x : tensor<3x5xf32>
  %init = tensor.empty() : tensor<3x5xf32>
  %r = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}
      ins(%a : tensor<3x5xf32>) outs(%init : tensor<3x5xf32>) {
    ^bb0(%v: f32, %unused: f32):
      %s = arith.mulf %v, %v : f32
      linalg.yield %s : f32
  } -> tensor<3x5xf32>
  return %r : tensor<3x5xf32>
}
