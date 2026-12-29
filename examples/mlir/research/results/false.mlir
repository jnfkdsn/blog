#map = affine_map<(d0) -> (d0)>
module {
  func.func @gate(%arg0: i1, %arg1: tensor<7xi32>, %arg2: memref<i32>) -> (tensor<7xi32>, i32) {
    %false = arith.constant false
    %c99_i32 = arith.constant 99 : i32
    %c-4_i32 = arith.constant -4 : i32
    %0:2 = scf.if %false -> (tensor<7xi32>, i32) {
      %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg1 : tensor<7xi32>) outs(%arg1 : tensor<7xi32>) {
      ^bb0(%in: i32, %out: i32):
        %2 = arith.maxsi %in, %c-4_i32 : i32
        %3 = arith.minsi %2, %c99_i32 : i32
        linalg.yield %3 : i32
      } -> tensor<7xi32>
      scf.yield %1, %c99_i32 : tensor<7xi32>, i32
    } else {
      scf.yield %arg1, %c-4_i32 : tensor<7xi32>, i32
    }
    return %0#0, %c-4_i32 : tensor<7xi32>, i32
  }
}
