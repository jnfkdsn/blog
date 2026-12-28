#col = affine_map<(i,j) -> (j)>
#id = affine_map<(i,j) -> (i,j)>
#swap = affine_map<(i,j) -> (j,i)>

func.func @stamp(%v: tensor<3xi32>, %dst: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %r = linalg.generic {
      indexing_maps = [#col, #id],
      iterator_types = ["parallel", "parallel"]
    } ins(%v : tensor<3xi32>) outs(%dst : tensor<2x3xi32>) {
    ^bb0(%x: i32, %old: i32):
      linalg.yield %x : i32
    } -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}

func.func @transpose(%x: tensor<2x3xi32>, %dst: tensor<3x2xi32>) -> tensor<3x2xi32> {
  %r = linalg.generic {
      indexing_maps = [#id, #swap],
      iterator_types = ["parallel", "parallel"]
    } ins(%x : tensor<2x3xi32>) outs(%dst : tensor<3x2xi32>) {
    ^bb0(%v: i32, %old: i32):
      linalg.yield %v : i32
    } -> tensor<3x2xi32>
  return %r : tensor<3x2xi32>
}

func.func @sum(%x: tensor<2x3xi32>, %init: tensor<3xi32>) -> tensor<3xi32> {
  %r = linalg.generic {
      indexing_maps = [#id, #col],
      iterator_types = ["reduction", "parallel"]
    } ins(%x : tensor<2x3xi32>) outs(%init : tensor<3xi32>) {
    ^bb0(%v: i32, %s: i32):
      %next = arith.addi %s, %v : i32
      linalg.yield %next : i32
    } -> tensor<3xi32>
  return %r : tensor<3xi32>
}

func.func @dot(%a: tensor<2x2xi32>, %b: tensor<2x3xi32>,
               %init: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %c = linalg.matmul ins(%a, %b : tensor<2x2xi32>, tensor<2x3xi32>)
                    outs(%init : tensor<2x3xi32>) -> tensor<2x3xi32>
  return %c : tensor<2x3xi32>
}
