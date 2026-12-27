// Each argument is a nonnegative dimension, not a tensor element.
func.func @pair(%x: i32, %y: i32) -> i32 {
  %m = arith.index_cast %x : i32 to index
  %n = arith.index_cast %y : i32 to index
  %a = tensor.from_elements %m : tensor<1xindex>
  %b = tensor.from_elements %n : tensor<1xindex>
  %ok = shape.is_broadcastable %a, %b : tensor<1xindex>, tensor<1xindex>
  %bit = arith.extui %ok : i1 to i32
  return %bit : i32
}
