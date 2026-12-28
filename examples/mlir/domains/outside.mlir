// Diagnostic probe only. This pair of types / signedness is NOT a listed
// TOSA RESCALE mode. Acceptance by the LLVM 20.1.8 validator is insufficient.
func.func @outside(%n: tensor<256xi32>) -> tensor<256xi8> {
  %r = tosa.rescale %n {
    input_zp = 0 : i32, output_zp = 128 : i32, multiplier = array<i32: 24576>,
    shift = array<i8: 14>, scale32 = false, double_round = false,
    per_channel = false, output_unsigned = true
  } : (tensor<256xi32>) -> tensor<256xi8>
  return %r : tensor<256xi8>
}
