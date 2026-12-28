module {
  func.func @patch(%arg0: tensor<?x5xi32>, %arg1: i32) -> (i32, i32, index) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %inserted = tensor.insert %arg1 into %arg0[%c1, %c2] : tensor<?x5xi32>
    %extracted = tensor.extract %arg0[%c1, %c2] : tensor<?x5xi32>
    %extracted_0 = tensor.extract %inserted[%c1, %c2] : tensor<?x5xi32>
    %dim = tensor.dim %inserted, %c0 : tensor<?x5xi32>
    return %extracted, %extracted_0, %dim : i32, i32, index
  }
  func.func @stripe(%arg0: tensor<2x5xi32>) -> tensor<2x5xi32> {
    %extracted_slice = tensor.extract_slice %arg0[1, 0] [1, 3] [1, 2] : tensor<2x5xi32> to tensor<3xi32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %arg0[0, 0] [1, 3] [1, 2] : tensor<3xi32> into tensor<2x5xi32>
    return %inserted_slice : tensor<2x5xi32>
  }
  func.func @join(%arg0: tensor<2x2xi32>, %arg1: tensor<2x3xi32>) -> tensor<2x5xi32> {
    %0 = tensor.empty() : tensor<2x5xi32>
    %inserted_slice = tensor.insert_slice %arg0 into %0[0, 0] [2, 2] [1, 1] : tensor<2x2xi32> into tensor<2x5xi32>
    %inserted_slice_0 = tensor.insert_slice %arg1 into %inserted_slice[0, 2] [2, 3] [1, 1] : tensor<2x3xi32> into tensor<2x5xi32>
    return %inserted_slice_0 : tensor<2x5xi32>
  }
  func.func @restore(%arg0: tensor<?x3x3xi32>) -> tensor<?x3x3xi32> {
    return %arg0 : tensor<?x3x3xi32>
  }
}
