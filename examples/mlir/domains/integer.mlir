// Both inputs use s=3/8, z=128. Output uses s=1/4, z=128.
// Input and output bytes represent unsigned codes.
#id = affine_map<(i) -> (i)>
func.func @add_codes(%a: memref<256xi8>, %b: memref<256xi8>,
                     %out: memref<256xi8>) attributes {llvm.emit_c_interface} {
  %x = bufferization.to_tensor %a restrict : memref<256xi8> to tensor<256xi8>
  %y = bufferization.to_tensor %b restrict : memref<256xi8> to tensor<256xi8>
  %c256 = arith.constant 256 : i32
  %init = tensor.empty() : tensor<256xi32>
  %n = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
      ins(%x, %y : tensor<256xi8>, tensor<256xi8>) outs(%init : tensor<256xi32>) {
    ^bb0(%u: i8, %v: i8, %old: i32):
      %p = arith.extui %u : i8 to i32
      %q = arith.extui %v : i8 to i32
      %sum = arith.addi %p, %q : i32
      %center = arith.subi %sum, %c256 : i32
      linalg.yield %center : i32
  } -> tensor<256xi32>
  // Use a listed signed 32 -> signed 8 rescale. Clip in centered units.
  %s = tosa.rescale %n {
    input_zp = 0 : i32, output_zp = 0 : i32, multiplier = array<i32: 24576>,
    shift = array<i8: 14>, scale32 = false, double_round = false,
    per_channel = false, output_unsigned = false
  } : (tensor<256xi32>) -> tensor<256xi8>
  // Signed 8 -> unsigned 8. Unit ratio, exact shift of the origin.
  %r = tosa.rescale %s {
    input_zp = 0 : i32, output_zp = 128 : i32, multiplier = array<i32: 16384>,
    shift = array<i8: 14>, scale32 = false, double_round = false,
    per_channel = false, output_unsigned = true
  } : (tensor<256xi8>) -> tensor<256xi8>
  bufferization.materialize_in_destination %r in restrict writable %out
      : (tensor<256xi8>, memref<256xi8>) -> ()
  return
}
