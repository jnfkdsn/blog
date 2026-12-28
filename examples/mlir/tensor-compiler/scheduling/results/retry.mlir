#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @product(%arg0: tensor<3x4xi32>, %arg1: tensor<4x5xi32>) -> tensor<3x5xi32> attributes {llvm.emit_c_interface} {
    %c2_i32 = arith.constant 2 : i32
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c0 = arith.constant 0 : index
    %c5_i32 = arith.constant 5 : i32
    %0 = tensor.empty() : tensor<3x5xi32>
    %1 = linalg.fill ins(%c5_i32 : i32) outs(%0 : tensor<3x5xi32>) -> tensor<3x5xi32>
    %2 = linalg.matmul ins(%arg0, %arg1 : tensor<3x4xi32>, tensor<4x5xi32>) outs(%1 : tensor<3x5xi32>) -> tensor<3x5xi32>
    %3 = scf.for %arg2 = %c0 to %c3 step %c1 iter_args(%arg3 = %0) -> (tensor<3x5xi32>) {
      %extracted_slice = tensor.extract_slice %2[%arg2, 0] [1, 5] [1, 1] : tensor<3x5xi32> to tensor<1x5xi32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, 0] [1, 5] [1, 1] : tensor<3x5xi32> to tensor<1x5xi32>
      %4 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<1x5xi32>) outs(%extracted_slice_0 : tensor<1x5xi32>) {
      ^bb0(%in: i32, %out: i32):
        %5 = arith.muli %in, %c2_i32 : i32
        linalg.yield %5 : i32
      } -> tensor<1x5xi32>
      %inserted_slice = tensor.insert_slice %4 into %arg3[%arg2, 0] [1, 5] [1, 1] : tensor<1x5xi32> into tensor<3x5xi32>
      scf.yield %inserted_slice : tensor<3x5xi32>
    }
    return %3 : tensor<3x5xi32>
  }
}
