module {
  func.func @window(%arg0: tensor<8xi32> {bufferization.access = "read-write"}, %arg1: tensor<4xi32> {bufferization.access = "read"}) -> (tensor<8xi32>, i32) attributes {"C_0[DEF: bbArg 0]"} {
    %c0 = arith.constant 0 : index
    %extracted_slice = tensor.extract_slice %arg0[0] [4] [1] {__inplace_operands_attr__ = ["false"]} : tensor<8xi32> to tensor<4xi32>
    %inserted_slice = tensor.insert_slice %arg1 into %arg0[0] [4] [1] {"C_0[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["true", "true"]} : tensor<4xi32> into tensor<8xi32>
    %extracted = tensor.extract %extracted_slice[%c0] {"C_0[READ: 0]", __inplace_operands_attr__ = ["true", "none"]} : tensor<4xi32>
    return {__equivalent_func_args__ = [0, -1], __inplace_operands_attr__ = ["true", "none"]} %inserted_slice, %extracted : tensor<8xi32>, i32
  }
}
