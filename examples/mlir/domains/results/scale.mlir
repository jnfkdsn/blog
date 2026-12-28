#map = affine_map<(d0) -> (d0)>
module {
  func.func @add_codes(%arg0: memref<256xi8>, %arg1: memref<256xi8>, %arg2: memref<256xi8>) attributes {llvm.emit_c_interface} {
    %0 = bufferization.to_tensor %arg0 restrict : memref<256xi8> to tensor<256xi8>
    %1 = bufferization.to_tensor %arg1 restrict : memref<256xi8> to tensor<256xi8>
    %c256_i32 = arith.constant 256 : i32
    %2 = tensor.empty() : tensor<256xi32>
    %3 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]} ins(%0, %1 : tensor<256xi8>, tensor<256xi8>) outs(%2 : tensor<256xi32>) {
    ^bb0(%in: i8, %in_1: i8, %out: i32):
      %8 = arith.extui %in : i8 to i32
      %9 = arith.extui %in_1 : i8 to i32
      %10 = arith.addi %8, %9 : i32
      %11 = arith.subi %10, %c256_i32 : i32
      linalg.yield %11 : i32
    } -> tensor<256xi32>
    %c24576_i32 = arith.constant 24576 : i32
    %c14_i8 = arith.constant 14 : i8
    %4 = tensor.empty() : tensor<256xi8>
    %5 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%3 : tensor<256xi32>) outs(%4 : tensor<256xi8>) {
    ^bb0(%in: i32, %out: i8):
      %c0_i32 = arith.constant 0 : i32
      %c0_i32_1 = arith.constant 0 : i32
      %8 = arith.subi %in, %c0_i32 : i32
      %9 = tosa.apply_scale %8, %c24576_i32, %c14_i8 {double_round = false} : (i32, i32, i8) -> i32
      %10 = arith.addi %9, %c0_i32_1 : i32
      %c-128_i32 = arith.constant -128 : i32
      %c127_i32 = arith.constant 127 : i32
      %11 = arith.maxsi %c-128_i32, %10 : i32
      %12 = arith.minsi %c127_i32, %11 : i32
      %13 = arith.trunci %12 : i32 to i8
      linalg.yield %13 : i8
    } -> tensor<256xi8>
    %c16384_i32 = arith.constant 16384 : i32
    %c14_i8_0 = arith.constant 14 : i8
    %6 = tensor.empty() : tensor<256xi8>
    %7 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%5 : tensor<256xi8>) outs(%6 : tensor<256xi8>) {
    ^bb0(%in: i8, %out: i8):
      %c0_i32 = arith.constant 0 : i32
      %c128_i32 = arith.constant 128 : i32
      %8 = arith.extsi %in : i8 to i32
      %9 = arith.subi %8, %c0_i32 : i32
      %10 = tosa.apply_scale %9, %c16384_i32, %c14_i8_0 {double_round = false} : (i32, i32, i8) -> i32
      %11 = arith.addi %10, %c128_i32 : i32
      %c0_i32_1 = arith.constant 0 : i32
      %c255_i32 = arith.constant 255 : i32
      %12 = arith.maxsi %c0_i32_1, %11 : i32
      %13 = arith.minsi %c255_i32, %12 : i32
      %14 = arith.trunci %13 : i32 to i8
      linalg.yield %14 : i8
    } -> tensor<256xi8>
    bufferization.materialize_in_destination %7 in restrict writable %arg2 : (tensor<256xi8>, memref<256xi8>) -> ()
    return
  }
}
