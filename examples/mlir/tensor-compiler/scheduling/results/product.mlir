#map = affine_map<(d0) -> (-d0 + 3, 2)>
#map1 = affine_map<(d0) -> (-d0 + 5, 3)>
#map2 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @product(%arg0: tensor<3x4xi32>, %arg1: tensor<4x5xi32>) -> tensor<3x5xi32> attributes {llvm.emit_c_interface} {
    %c2_i32 = arith.constant 2 : i32
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c5_i32 = arith.constant 5 : i32
    %0 = tensor.empty() : tensor<3x5xi32>
    %1 = linalg.fill ins(%c5_i32 : i32) outs(%0 : tensor<3x5xi32>) -> tensor<3x5xi32>
    %2 = scf.for %arg2 = %c0 to %c3 step %c2 iter_args(%arg3 = %0) -> (tensor<3x5xi32>) {
      %3 = scf.for %arg4 = %c0 to %c5 step %c3 iter_args(%arg5 = %arg3) -> (tensor<3x5xi32>) {
        %4 = affine.min #map(%arg2)
        %5 = affine.min #map1(%arg4)
        %extracted_slice = tensor.extract_slice %arg0[%arg2, 0] [%4, 4] [1, 1] : tensor<3x4xi32> to tensor<?x4xi32>
        %extracted_slice_0 = tensor.extract_slice %arg1[0, %arg4] [4, %5] [1, 1] : tensor<4x5xi32> to tensor<4x?xi32>
        %extracted_slice_1 = tensor.extract_slice %1[%arg2, %arg4] [%4, %5] [1, 1] : tensor<3x5xi32> to tensor<?x?xi32>
        %6 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<?x4xi32>, tensor<4x?xi32>) outs(%extracted_slice_1 : tensor<?x?xi32>) -> tensor<?x?xi32>
        %extracted_slice_2 = tensor.extract_slice %arg5[%arg2, %arg4] [%4, %5] [1, 1] : tensor<3x5xi32> to tensor<?x?xi32>
        %7 = linalg.generic {indexing_maps = [#map2, #map2], iterator_types = ["parallel", "parallel"]} ins(%6 : tensor<?x?xi32>) outs(%extracted_slice_2 : tensor<?x?xi32>) {
        ^bb0(%in: i32, %out: i32):
          %8 = arith.muli %in, %c2_i32 : i32
          linalg.yield %8 : i32
        } -> tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %7 into %arg5[%arg2, %arg4] [%4, %5] [1, 1] : tensor<?x?xi32> into tensor<3x5xi32>
        scf.yield %inserted_slice : tensor<3x5xi32>
      }
      scf.yield %3 : tensor<3x5xi32>
    }
    return %2 : tensor<3x5xi32>
  }
}
