#map = affine_map<(d0) -> (-d0 + 7, 3)>
#map1 = affine_map<(d0) -> (d0)>
module {
  func.func @gate(%arg0: i1, %arg1: tensor<7xi32>, %arg2: memref<i32>) -> tensor<7xi32> {
    %c3 = arith.constant 3 : index
    %c7 = arith.constant 7 : index
    %c0 = arith.constant 0 : index
    %c-4_i32 = arith.constant -4 : i32
    %c99_i32 = arith.constant 99 : i32
    %0 = scf.if %arg0 -> (tensor<7xi32>) {
      %1 = scf.for %arg3 = %c0 to %c7 step %c3 iter_args(%arg4 = %arg1) -> (tensor<7xi32>) {
        %2 = affine.min #map(%arg3)
        %extracted_slice = tensor.extract_slice %arg1[%arg3] [%2] [1] : tensor<7xi32> to tensor<?xi32>
        %extracted_slice_0 = tensor.extract_slice %arg4[%arg3] [%2] [1] : tensor<7xi32> to tensor<?xi32>
        %3 = linalg.generic {indexing_maps = [#map1, #map1], iterator_types = ["parallel"]} ins(%extracted_slice : tensor<?xi32>) outs(%extracted_slice_0 : tensor<?xi32>) {
        ^bb0(%in: i32, %out: i32):
          %4 = arith.maxsi %in, %c-4_i32 : i32
          %5 = arith.minsi %4, %c99_i32 : i32
          linalg.yield %5 : i32
        } -> tensor<?xi32>
        %inserted_slice = tensor.insert_slice %3 into %arg4[%arg3] [%2] [1] : tensor<?xi32> into tensor<7xi32>
        scf.yield %inserted_slice : tensor<7xi32>
      }
      scf.yield %1 : tensor<7xi32>
    } else {
      scf.yield %arg1 : tensor<7xi32>
    }
    return %0 : tensor<7xi32>
  }
}
