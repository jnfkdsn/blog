func.func @mm_at(%i: index, %j: index) -> f32 {
  %a = arith.constant dense<[[1.0, -2.0, 3.0], [4.0, 0.0, -1.0]]> : tensor<2x3xf32>
  %b = arith.constant dense<[[2.0, 0.0], [1.0, 5.0], [1.0, -2.0]]> : tensor<3x2xf32>
  %r = func.call @mm(%a, %b) : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
  %v = tensor.extract %r[%i, %j] : tensor<2x2xf32>
  return %v : f32
}
