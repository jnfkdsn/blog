#vec = #sparse_tensor.encoding<{ map = (i) -> (i : compressed) }>
#id = affine_map<(i) -> (i)>

func.func @sum(%a: tensor<6xi32, #vec>, %b: tensor<6xi32, #vec>) -> tensor<6xi32, #vec> {
  %init = tensor.empty() : tensor<6xi32, #vec>
  %r = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
    ins(%a, %b : tensor<6xi32, #vec>, tensor<6xi32, #vec>)
    outs(%init : tensor<6xi32, #vec>) {
    ^bb0(%u: i32, %v: i32, %old: i32):
      %w = arith.addi %u, %v : i32
      linalg.yield %w : i32
  } -> tensor<6xi32, #vec>
  return %r : tensor<6xi32, #vec>
}

func.func @product(%a: tensor<6xi32, #vec>, %b: tensor<6xi32, #vec>) -> tensor<6xi32, #vec> {
  %init = tensor.empty() : tensor<6xi32, #vec>
  %r = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
    ins(%a, %b : tensor<6xi32, #vec>, tensor<6xi32, #vec>)
    outs(%init : tensor<6xi32, #vec>) {
    ^bb0(%u: i32, %v: i32, %old: i32):
      %w = arith.muli %u, %v : i32
      linalg.yield %w : i32
  } -> tensor<6xi32, #vec>
  return %r : tensor<6xi32, #vec>
}

func.func @main() {
  %x = arith.constant dense<[2, 0, 3, 0, 4, 0]> : tensor<6xi32>
  %y = arith.constant dense<[0, 5, -3, 0, 6, 7]> : tensor<6xi32>
  %a = sparse_tensor.convert %x : tensor<6xi32> to tensor<6xi32, #vec>
  %b = sparse_tensor.convert %y : tensor<6xi32> to tensor<6xi32, #vec>
  %s = func.call @sum(%a, %b) : (tensor<6xi32, #vec>, tensor<6xi32, #vec>) -> tensor<6xi32, #vec>
  %p = func.call @product(%a, %b) : (tensor<6xi32, #vec>, tensor<6xi32, #vec>) -> tensor<6xi32, #vec>
  sparse_tensor.print %s : tensor<6xi32, #vec>
  sparse_tensor.print %p : tensor<6xi32, #vec>
  bufferization.dealloc_tensor %a : tensor<6xi32, #vec>
  bufferization.dealloc_tensor %b : tensor<6xi32, #vec>
  bufferization.dealloc_tensor %s : tensor<6xi32, #vec>
  bufferization.dealloc_tensor %p : tensor<6xi32, #vec>
  return
}
