// Same output and scalar body. Only the input maps and tensor shapes differ.
#a = affine_map<(i,j,k) -> (i,k)>
#at = affine_map<(i,j,k) -> (k,i)>
#b = affine_map<(i,j,k) -> (k,j)>
#bt = affine_map<(i,j,k) -> (j,k)>
#c = affine_map<(i,j,k) -> (i,j)>

func.func @a_b(%a: tensor<2x4xi32>, %b: tensor<4x3xi32>, %d: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %r = linalg.generic {
      indexing_maps = [#a, #b, #c],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2x4xi32>, tensor<4x3xi32>) outs(%d : tensor<2x3xi32>) {
    ^bb0(%x: i32, %y: i32, %acc: i32):
      %p = arith.muli %x, %y : i32
      %s = arith.addi %acc, %p : i32
      linalg.yield %s : i32
    } -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}

func.func @at_b(%a: tensor<4x2xi32>, %b: tensor<4x3xi32>, %d: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %r = linalg.generic {
      indexing_maps = [#at, #b, #c],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<4x2xi32>, tensor<4x3xi32>) outs(%d : tensor<2x3xi32>) {
    ^bb0(%x: i32, %y: i32, %acc: i32):
      %p = arith.muli %x, %y : i32
      %s = arith.addi %acc, %p : i32
      linalg.yield %s : i32
    } -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}

func.func @a_bt(%a: tensor<2x4xi32>, %b: tensor<3x4xi32>, %d: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %r = linalg.generic {
      indexing_maps = [#a, #bt, #c],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<2x4xi32>, tensor<3x4xi32>) outs(%d : tensor<2x3xi32>) {
    ^bb0(%x: i32, %y: i32, %acc: i32):
      %p = arith.muli %x, %y : i32
      %s = arith.addi %acc, %p : i32
      linalg.yield %s : i32
    } -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}

func.func @at_bt(%a: tensor<4x2xi32>, %b: tensor<3x4xi32>, %d: tensor<2x3xi32>) -> tensor<2x3xi32> {
  %r = linalg.generic {
      indexing_maps = [#at, #bt, #c],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b : tensor<4x2xi32>, tensor<3x4xi32>) outs(%d : tensor<2x3xi32>) {
    ^bb0(%x: i32, %y: i32, %acc: i32):
      %p = arith.muli %x, %y : i32
      %s = arith.addi %acc, %p : i32
      linalg.yield %s : i32
    } -> tensor<2x3xi32>
  return %r : tensor<2x3xi32>
}
