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
      %c0_i32_2 = arith.constant 0 : i32
      %c1_i64 = arith.constant 1 : i64
      %c31_i32 = arith.constant 31 : i32
      %9 = arith.extui %c14_i8 : i8 to i32
      %10 = arith.extsi %8 : i32 to i64
      %11 = arith.extsi %c24576_i32 : i32 to i64
      %12 = arith.muli %10, %11 : i64
      %13 = arith.extui %9 : i32 to i64
      %14 = arith.shli %c1_i64, %13 : i64
      %15 = arith.shrui %14, %c1_i64 : i64
      %16 = arith.addi %12, %15 : i64
      %17 = arith.shrsi %16, %13 : i64
      %18 = arith.trunci %17 : i64 to i32
      %19 = arith.addi %18, %c0_i32_1 : i32
      %c-128_i32 = arith.constant -128 : i32
      %c127_i32 = arith.constant 127 : i32
      %20 = arith.maxsi %c-128_i32, %19 : i32
      %21 = arith.minsi %c127_i32, %20 : i32
      %22 = arith.trunci %21 : i32 to i8
      linalg.yield %22 : i8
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
      %c0_i32_1 = arith.constant 0 : i32
      %c1_i64 = arith.constant 1 : i64
      %c31_i32 = arith.constant 31 : i32
      %10 = arith.extui %c14_i8_0 : i8 to i32
      %11 = arith.extsi %9 : i32 to i64
      %12 = arith.extsi %c16384_i32 : i32 to i64
      %13 = arith.muli %11, %12 : i64
      %14 = arith.extui %10 : i32 to i64
      %15 = arith.shli %c1_i64, %14 : i64
      %16 = arith.shrui %15, %c1_i64 : i64
      %17 = arith.addi %13, %16 : i64
      %18 = arith.shrsi %17, %14 : i64
      %19 = arith.trunci %18 : i64 to i32
      %20 = arith.addi %19, %c128_i32 : i32
      %c0_i32_2 = arith.constant 0 : i32
      %c255_i32 = arith.constant 255 : i32
      %21 = arith.maxsi %c0_i32_2, %20 : i32
      %22 = arith.minsi %c255_i32, %21 : i32
      %23 = arith.trunci %22 : i32 to i8
      linalg.yield %23 : i8
    } -> tensor<256xi8>
    bufferization.materialize_in_destination %7 in restrict writable %arg2 : (tensor<256xi8>, memref<256xi8>) -> ()
    return
  }
}
