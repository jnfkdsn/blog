#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = tensor.dim %arg2, %c0_0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %c0_3 = arith.constant 0 : index
    %dim_4 = tensor.dim %arg1, %c0_3 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = tensor.dim %arg1, %c1_5 : tensor<?x?xi32>
    %c1_7 = arith.constant 1 : index
    %dim_8 = tensor.dim %arg2, %c1_7 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = tensor.dim %arg1, %c1_9 : tensor<?x?xi32>
    %c0_11 = arith.constant 0 : index
    %dim_12 = tensor.dim %arg3, %c0_11 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %empty = tensor.empty(%dim_1, %dim_8) : tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %4 : tensor<?xi32>, tensor<?x?xi32>) outs(%empty : tensor<?x?xi32>) {
    ^bb0(%in: i32, %out: i32, %unused: i32):
      %6 = arith.addi %out, %in : i32
      linalg.yield %6 : i32
    } -> tensor<?x?xi32>
    return %4, %5 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %c0_0 = arith.constant 0 : index
    %dim_1 = tensor.dim %arg2, %c0_0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_1 : index
    cf.assert %0, "M mismatch"
    %c1 = arith.constant 1 : index
    %dim_2 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %c0_3 = arith.constant 0 : index
    %dim_4 = tensor.dim %arg1, %c0_3 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_2, %dim_4 : index
    cf.assert %1, "K mismatch"
    %c1_5 = arith.constant 1 : index
    %dim_6 = tensor.dim %arg1, %c1_5 : tensor<?x?xi32>
    %c1_7 = arith.constant 1 : index
    %dim_8 = tensor.dim %arg2, %c1_7 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_6, %dim_8 : index
    cf.assert %2, "N mismatch"
    %c1_9 = arith.constant 1 : index
    %dim_10 = tensor.dim %arg1, %c1_9 : tensor<?x?xi32>
    %c0_11 = arith.constant 0 : index
    %dim_12 = tensor.dim %arg3, %c0_11 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_10, %dim_12 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %empty = tensor.empty(%dim_1, %dim_8) : tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1, #map1], iterator_types = ["parallel", "parallel"]} ins(%arg3, %4 : tensor<?xi32>, tensor<?x?xi32>) outs(%empty : tensor<?x?xi32>) {
    ^bb0(%in: i32, %out: i32, %unused: i32):
      %6 = arith.addi %out, %in : i32
      linalg.yield %6 : i32
    } -> tensor<?x?xi32>
    return %5 : tensor<?x?xi32>
  }
}
