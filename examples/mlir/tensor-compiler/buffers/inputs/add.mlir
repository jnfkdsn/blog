func.func @step(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %a = my.add_one %x : tensor<2x2xf32>
  return %a : tensor<2x2xf32>
}

func.func @witness(%x: tensor<2x2xf32>) -> (tensor<2x2xf32>, f32) {
  %i = arith.constant 0 : index
  %a = my.add_one %x : tensor<2x2xf32>
  %v = tensor.extract %x[%i,%i] : tensor<2x2xf32>
  return %a, %v : tensor<2x2xf32>, f32
}

func.func @fork(%x: tensor<2x2xf32>, %v: f32) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %a = my.add_one %x : tensor<2x2xf32>
  %b = linalg.fill ins(%v : f32) outs(%x : tensor<2x2xf32>) -> tensor<2x2xf32>
  return %a, %b : tensor<2x2xf32>, tensor<2x2xf32>
}
