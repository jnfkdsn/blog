module {
  func.func @slice(%arg0: tensor<3x4xi32>, %arg1: tensor<4x5xi32>, %arg2: tensor<3x5xi32>) -> (tensor<1x2xi32>, tensor<1x2xi32>) {
    %extracted_slice = tensor.extract_slice %arg0[2, 0] [1, 4] [1, 1] : tensor<3x4xi32> to tensor<1x4xi32>
    %extracted_slice_0 = tensor.extract_slice %arg1[0, 1] [4, 2] [1, 1] : tensor<4x5xi32> to tensor<4x2xi32>
    %extracted_slice_1 = tensor.extract_slice %arg2[2, 1] [1, 2] [1, 1] : tensor<3x5xi32> to tensor<1x2xi32>
    %0 = linalg.matmul ins(%extracted_slice, %extracted_slice_0 : tensor<1x4xi32>, tensor<4x2xi32>) outs(%extracted_slice_1 : tensor<1x2xi32>) -> tensor<1x2xi32>
    return %0, %0 : tensor<1x2xi32>, tensor<1x2xi32>
  }
}
