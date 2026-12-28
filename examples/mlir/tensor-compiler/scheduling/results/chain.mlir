#map = affine_map<(d0) -> (-d0 + 3, 2)>
#map1 = affine_map<(d0) -> (-d0 + 5, 3)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @chain(%arg0: tensor<3x5xf32> {bufferization.writable = false}) -> tensor<3x5xf32> {
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %0 = tensor.empty() : tensor<3x5xf32>
    %1 = scf.for %arg1 = %c0 to %c3 step %c2 iter_args(%arg2 = %0) -> (tensor<3x5xf32>) {
      %2 = scf.for %arg3 = %c0 to %c5 step %c3 iter_args(%arg4 = %arg2) -> (tensor<3x5xf32>) {
        %3 = affine.min #map(%arg1)
        %4 = affine.min #map1(%arg3)
        %extracted_slice = tensor.extract_slice %arg0[%arg1, %arg3] [%3, %4] [1, 1] : tensor<3x5xf32> to tensor<?x?xf32>
        %5 = my.add_one %extracted_slice : tensor<?x?xf32>
        %extracted_slice_0 = tensor.extract_slice %arg4[%arg1, %arg3] [%3, %4] [1, 1] : tensor<3x5xf32> to tensor<?x?xf32>
        %6 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%5 : tensor<?x?xf32>) outs(%extracted_slice_0 : tensor<?x?xf32>) {
        ^bb0(%in: f32, %out: f32):
          %7 = arith.mulf %in, %in : f32
          linalg.yield %7 : f32
        } -> tensor<?x?xf32>
        %inserted_slice = tensor.insert_slice %6 into %arg4[%arg1, %arg3] [%3, %4] [1, 1] : tensor<?x?xf32> into tensor<3x5xf32>
        scf.yield %inserted_slice : tensor<3x5xf32>
      }
      scf.yield %2 : tensor<3x5xf32>
    }
    return %1 : tensor<3x5xf32>
  }
}
