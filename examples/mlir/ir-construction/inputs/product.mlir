func.func @product(%a: tensor<3x4xi32>, %b: tensor<4x5xi32>) -> tensor<3x5xi32>
    attributes {llvm.emit_c_interface} {
  %five = arith.constant 5 : i32
  %init = tensor.empty() : tensor<3x5xi32>
  %c = linalg.fill ins(%five : i32) outs(%init : tensor<3x5xi32>) -> tensor<3x5xi32>
  %p = linalg.matmul ins(%a, %b : tensor<3x4xi32>, tensor<4x5xi32>)
                      outs(%c : tensor<3x5xi32>) -> tensor<3x5xi32>
  %dest = tensor.empty() : tensor<3x5xi32>
  %y = linalg.generic {
      indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (i,j)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%p : tensor<3x5xi32>) outs(%dest : tensor<3x5xi32>) {
    ^bb0(%v: i32, %unused: i32):
      %two = arith.constant 2 : i32
      %r = arith.muli %v, %two : i32
      linalg.yield %r : i32
    } -> tensor<3x5xi32>
  return %y : tensor<3x5xi32>
}
