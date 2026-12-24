module {
  func.func @update(%arg0: tensor<4xi32> {bufferization.access = "read-write"}, %arg1: i32) -> tensor<4xi32> {
    %c0 = arith.constant 0 : index
    %inserted = tensor.insert %arg1 into %arg0[%c0] {__inplace_operands_attr__ = ["none", "true", "none"]} : tensor<4xi32>
    return {__equivalent_func_args__ = [0], __inplace_operands_attr__ = ["true"]} %inserted : tensor<4xi32>
  }
  func.func @observe(%arg0: tensor<4xi32> {bufferization.access = "read"}, %arg1: i32) -> (tensor<4xi32>, i32) attributes {"C_1[DEF: bbArg 0]"} {
    %c0 = arith.constant 0 : index
    %inserted = tensor.insert %arg1 into %arg0[%c0] {"C_1[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["none", "false", "none"]} : tensor<4xi32>
    %extracted = tensor.extract %arg0[%c0] {"C_1[READ: 0]", __inplace_operands_attr__ = ["true", "none"]} : tensor<4xi32>
    return {__inplace_operands_attr__ = ["true", "none"]} %inserted, %extracted : tensor<4xi32>, i32
  }
  func.func @early(%arg0: tensor<4xi32> {bufferization.access = "read-write"}, %arg1: i32) -> (tensor<4xi32>, i32) {
    %c0 = arith.constant 0 : index
    %extracted = tensor.extract %arg0[%c0] {__inplace_operands_attr__ = ["true", "none"]} : tensor<4xi32>
    %inserted = tensor.insert %arg1 into %arg0[%c0] {__inplace_operands_attr__ = ["none", "true", "none"]} : tensor<4xi32>
    return {__equivalent_func_args__ = [0, -1], __inplace_operands_attr__ = ["true", "none"]} %inserted, %extracted : tensor<4xi32>, i32
  }
  func.func @fill(%arg0: tensor<4xi32> {bufferization.access = "read"}, %arg1: i32) -> (tensor<4xi32>, i32) attributes {"C_0[DEF: bbArg 0]"} {
    %c0 = arith.constant 0 : index
    %0 = linalg.fill {"C_0[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["none", "false"]} ins(%arg1 : i32) outs(%arg0 : tensor<4xi32>) -> tensor<4xi32>
    %extracted = tensor.extract %arg0[%c0] {"C_0[READ: 0]", __inplace_operands_attr__ = ["true", "none"]} : tensor<4xi32>
    return {__inplace_operands_attr__ = ["true", "none"]} %0, %extracted : tensor<4xi32>, i32
  }
}
