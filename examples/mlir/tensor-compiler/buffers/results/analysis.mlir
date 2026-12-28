#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: tensor<?x?xi32> {bufferization.access = "read"}, %arg1: tensor<?x?xi32> {bufferization.access = "read"}, %arg2: tensor<?x?xi32> {bufferization.access = "read", bufferization.writable = false}, %arg3: tensor<?xi32> {bufferization.access = "read"}) -> (tensor<?x?xi32>, tensor<?x?xi32>) attributes {"W_0[NOT-WRITABLE: bbArg 2]"} {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg0, %c0 : tensor<?x?xi32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg2, %c0_0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg0, %c1 : tensor<?x?xi32>
    %c0_3 = arith.constant 0 : index
    %dim_4 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c0_3 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c1_5 : tensor<?x?xi32>
    %c1_7 = arith.constant 1 : index
    %dim_8 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg2, %c1_7 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c1_9 : tensor<?x?xi32>
    %c0_11 = arith.constant 0 : index
    %dim_12 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg3, %c0_11 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul {"C_1[DEF: result 0]", __inplace_operands_attr__ = ["true", "true", "false"]} ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : tensor<?xi32>) outs(%4 : tensor<?x?xi32>) attrs =  {"C_1[CONFL-WRITE: 1]", __inplace_operands_attr__ = ["true", "false"]} {
    ^bb0(%in: i32, %out: i32):
      %6 = arith.addi %out, %in : i32
      linalg.yield %6 : i32
    } -> tensor<?x?xi32>
    return {"C_1[READ: 0]", __inplace_operands_attr__ = ["true", "true"]} %4, %5 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32> {bufferization.access = "read"}, %arg1: tensor<?x?xi32> {bufferization.access = "read"}, %arg2: tensor<?x?xi32> {bufferization.access = "read", bufferization.writable = false}, %arg3: tensor<?xi32> {bufferization.access = "read"}) -> tensor<?x?xi32> attributes {"W_2[NOT-WRITABLE: bbArg 2]"} {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg0, %c0 : tensor<?x?xi32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg2, %c0_0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg0, %c1 : tensor<?x?xi32>
    %c0_3 = arith.constant 0 : index
    %dim_4 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c0_3 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c1_5 : tensor<?x?xi32>
    %c1_7 = arith.constant 1 : index
    %dim_8 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg2, %c1_7 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg1, %c1_9 : tensor<?x?xi32>
    %c0_11 = arith.constant 0 : index
    %dim_12 = tensor.dim {__inplace_operands_attr__ = ["true", "none"]} %arg3, %c0_11 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul {__inplace_operands_attr__ = ["true", "true", "false"]} ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3 : tensor<?xi32>) outs(%4 : tensor<?x?xi32>) attrs =  {__inplace_operands_attr__ = ["true", "true"]} {
    ^bb0(%in: i32, %out: i32):
      %6 = arith.addi %out, %in : i32
      linalg.yield %6 : i32
    } -> tensor<?x?xi32>
    return {__inplace_operands_attr__ = ["true"]} %5 : tensor<?x?xi32>
  }
  func.func @probe() -> i32 {
    %cst = arith.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi32>
    %cst_0 = arith.constant dense<[[2, 0, -1], [1, 3, 2]]> : tensor<2x3xi32>
    %cst_1 = arith.constant dense<[[5, 6, 7], [8, 9, 10]]> : tensor<2x3xi32>
    %cst_2 = arith.constant dense<[10, -2, 4]> : tensor<3xi32>
    %cast = tensor.cast %cst {__inplace_operands_attr__ = ["true"]} : tensor<2x2xi32> to tensor<?x?xi32>
    %cast_3 = tensor.cast %cst_0 {__inplace_operands_attr__ = ["true"]} : tensor<2x3xi32> to tensor<?x?xi32>
    %cast_4 = tensor.cast %cst_1 {__inplace_operands_attr__ = ["true"]} : tensor<2x3xi32> to tensor<?x?xi32>
    %cast_5 = tensor.cast %cst_2 {__inplace_operands_attr__ = ["true"]} : tensor<3xi32> to tensor<?xi32>
    %0:2 = call @both(%cast, %cast_3, %cast_4, %cast_5) {__inplace_operands_attr__ = ["true", "true", "true", "true"]} : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>)
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %extracted = tensor.extract %0#0[%c1, %c0] {__inplace_operands_attr__ = ["true", "none", "none"]} : tensor<?x?xi32>
    %extracted_6 = tensor.extract %0#1[%c1, %c0] {__inplace_operands_attr__ = ["true", "none", "none"]} : tensor<?x?xi32>
    %1 = arith.addi %extracted, %extracted_6 : i32
    return %1 : i32
  }
}
