#map = affine_map<()[s0] -> (s0 ceildiv 2)>
#map1 = affine_map<()[s0] -> (s0 ceildiv 3)>
#map2 = affine_map<(d0) -> (d0 * 2)>
#map3 = affine_map<(d0) -> (d0 * 3)>
#map4 = affine_map<(d0)[s0] -> (d0 * -2 + s0, 2)>
#map5 = affine_map<(d0)[s0] -> (d0 * -3 + s0, 3)>
#map6 = affine_map<(d0, d1) -> (d1)>
#map7 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_0 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %5 = affine.apply #map()[%dim_0]
    %6 = affine.apply #map1()[%dim_5]
    %7 = scf.forall (%arg4, %arg5) in (%5, %6) shared_outs(%arg6 = %4) -> (tensor<?x?xi32>) {
      %8 = affine.apply #map2(%arg4)
      %9 = affine.apply #map3(%arg5)
      %10 = affine.min #map4(%arg4)[%dim_0]
      %11 = affine.min #map5(%arg5)[%dim_5]
      %extracted_slice = tensor.extract_slice %arg3[%9] [%11] [1] : tensor<?xi32> to tensor<?xi32>
      %extracted_slice_6 = tensor.extract_slice %arg6[%8, %9] [%10, %11] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
      %12 = linalg.generic {indexing_maps = [#map6, #map7], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<?xi32>) outs(%extracted_slice_6 : tensor<?x?xi32>) {
      ^bb0(%in: i32, %out: i32):
        %13 = arith.addi %out, %in : i32
        linalg.yield %13 : i32
      } -> tensor<?x?xi32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %12 into %arg6[%8, %9] [%10, %11] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
      }
    }
    return %4, %7 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_0 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %4 = linalg.matmul ins(%arg0, %arg1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%arg2 : tensor<?x?xi32>) -> tensor<?x?xi32>
    %5 = affine.apply #map()[%dim_0]
    %6 = affine.apply #map1()[%dim_5]
    %7 = scf.forall (%arg4, %arg5) in (%5, %6) shared_outs(%arg6 = %4) -> (tensor<?x?xi32>) {
      %8 = affine.apply #map2(%arg4)
      %9 = affine.apply #map3(%arg5)
      %10 = affine.min #map4(%arg4)[%dim_0]
      %11 = affine.min #map5(%arg5)[%dim_5]
      %extracted_slice = tensor.extract_slice %arg3[%9] [%11] [1] : tensor<?xi32> to tensor<?xi32>
      %extracted_slice_6 = tensor.extract_slice %arg6[%8, %9] [%10, %11] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
      %12 = linalg.generic {indexing_maps = [#map6, #map7], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<?xi32>) outs(%extracted_slice_6 : tensor<?x?xi32>) {
      ^bb0(%in: i32, %out: i32):
        %13 = arith.addi %out, %in : i32
        linalg.yield %13 : i32
      } -> tensor<?x?xi32>
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %12 into %arg6[%8, %9] [%10, %11] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
      }
    }
    return %7 : tensor<?x?xi32>
  }
}
