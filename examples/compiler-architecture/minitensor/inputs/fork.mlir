func.func @entry(%x: tensor<2x2xf32>, %w0: tensor<2x2xf32>, %b0: tensor<2xf32>,
                 %w1: tensor<2x2xf32>, %b1: tensor<2xf32>)
    -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %c = "mt.matmul"(%x, %w0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %z = "mt.bias_add"(%c, %b0) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %h = "mt.relu"(%z) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %p = "mt.matmul"(%h, %w1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %u = "mt.bias_add"(%h, %b1) : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %q = "mt.relu"(%u) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  return %p, %q : tensor<2x2xf32>, tensor<2x2xf32>
}
