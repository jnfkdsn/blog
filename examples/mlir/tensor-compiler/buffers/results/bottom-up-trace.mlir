module {
  func.func @step(%arg0: tensor<2x2xf32> {bufferization.access = "read-write"}) -> tensor<2x2xf32> {
    %0 = my.add_one %arg0 {__inplace_operands_attr__ = ["true"]} : tensor<2x2xf32>
    return {__equivalent_func_args__ = [0], __inplace_operands_attr__ = ["true"]} %0 : tensor<2x2xf32>
  }
  func.func @witness(%arg0: tensor<2x2xf32> {bufferization.access = "read"}) -> (tensor<2x2xf32>, f32) attributes {"C_0[DEF: bbArg 0]"} {
    %c0 = arith.constant 0 : index
    %0 = my.add_one %arg0 {"C_0[CONFL-WRITE: 0]", __inplace_operands_attr__ = ["false"]} : tensor<2x2xf32>
    %extracted = tensor.extract %arg0[%c0, %c0] {"C_0[READ: 0]", __inplace_operands_attr__ = ["true", "none", "none"]} : tensor<2x2xf32>
    return {__inplace_operands_attr__ = ["true", "none"]} %0, %extracted : tensor<2x2xf32>, f32
  }
  func.func @fork(%arg0: tensor<2x2xf32> {bufferization.access = "read-write"}, %arg1: f32) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
    %0 = my.add_one %arg0 {"C_1[DEF: result 0]", __inplace_operands_attr__ = ["false"]} : tensor<2x2xf32>
    %1 = linalg.fill {"C_1[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["none", "true"]} ins(%arg1 : f32) outs(%arg0 : tensor<2x2xf32>) -> tensor<2x2xf32>
    return {"C_1[READ: 0]", __equivalent_func_args__ = [-1, 0], __inplace_operands_attr__ = ["true", "true"]} %0, %1 : tensor<2x2xf32>, tensor<2x2xf32>
  }
}
