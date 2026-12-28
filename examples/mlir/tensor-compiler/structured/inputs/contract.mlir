// Both functions use the same checked operation. Only the callers differ.
func.func @both(%a: tensor<?x?xi32>, %b: tensor<?x?xi32>,
                %init: tensor<?x?xi32> {bufferization.writable = false}, %bias: tensor<?xi32>)
              -> (tensor<?x?xi32>, tensor<?x?xi32>) {
  %c, %z = "lesson.matmul_bias"(%a, %b, %init, %bias)
      : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
     -> (tensor<?x?xi32>, tensor<?x?xi32>)
  return %c, %z : tensor<?x?xi32>, tensor<?x?xi32>
}

func.func @last(%a: tensor<?x?xi32>, %b: tensor<?x?xi32>,
                %init: tensor<?x?xi32> {bufferization.writable = false}, %bias: tensor<?xi32>) -> tensor<?x?xi32> {
  %c, %z = "lesson.matmul_bias"(%a, %b, %init, %bias)
      : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
     -> (tensor<?x?xi32>, tensor<?x?xi32>)
  return %z : tensor<?x?xi32>
}
