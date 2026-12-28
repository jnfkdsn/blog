// init has dynamic width. B and bias already disagree.
func.func @bad(%a: tensor<2x3xi32>, %b: tensor<3x4xi32>,
               %init: tensor<2x?xi32>, %bias: tensor<5xi32>) {
  %c, %z = "lesson.matmul_bias"(%a, %b, %init, %bias)
      : (tensor<2x3xi32>, tensor<3x4xi32>, tensor<2x?xi32>, tensor<5xi32>)
     -> (tensor<2x?xi32>, tensor<2x?xi32>)
  return
}
