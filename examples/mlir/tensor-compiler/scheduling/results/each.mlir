#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0, d1) -> (d1)>
#map3 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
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
    %5 = tensor.empty(%dim_0, %dim_4) : tensor<?x?xi32>
    %6 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %5) -> (tensor<?x?xi32>) {
      %7 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %8 = affine.min #map(%arg4)[%dim_0]
        %9 = affine.min #map1(%arg6)[%dim_5]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%9] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_6 = tensor.extract_slice %arg0[%arg4, 0] [%8, %dim_1] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %extracted_slice_7 = tensor.extract_slice %arg1[0, %arg6] [%dim_1, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %extracted_slice_8 = tensor.extract_slice %arg2[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %10 = linalg.matmul ins(%extracted_slice_6, %extracted_slice_7 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%extracted_slice_8 : tensor<?x?xi32>) -> tensor<?x?xi32>
        %extracted_slice_9 = tensor.extract_slice %arg7[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %11 = linalg.generic {indexing_maps = [#map2, #map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice, %10 : tensor<?xi32>, tensor<?x?xi32>) outs(%extracted_slice_9 : tensor<?x?xi32>) {
        ^bb0(%in: i32, %in_10: i32, %out: i32):
          %12 = arith.addi %in_10, %in : i32
          linalg.yield %12 : i32
        } -> tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %11 into %arg7[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %7 : tensor<?x?xi32>
    }
    return %4, %6 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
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
    %4 = tensor.empty(%dim_0, %dim_4) : tensor<?x?xi32>
    %5 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %4) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = affine.min #map(%arg4)[%dim_0]
        %8 = affine.min #map1(%arg6)[%dim_5]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%8] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_6 = tensor.extract_slice %arg0[%arg4, 0] [%7, %dim_1] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %extracted_slice_7 = tensor.extract_slice %arg1[0, %arg6] [%dim_1, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %extracted_slice_8 = tensor.extract_slice %arg2[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %9 = linalg.matmul ins(%extracted_slice_6, %extracted_slice_7 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%extracted_slice_8 : tensor<?x?xi32>) -> tensor<?x?xi32>
        %extracted_slice_9 = tensor.extract_slice %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %10 = linalg.generic {indexing_maps = [#map2, #map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice, %9 : tensor<?xi32>, tensor<?x?xi32>) outs(%extracted_slice_9 : tensor<?x?xi32>) {
        ^bb0(%in: i32, %in_10: i32, %out: i32):
          %11 = arith.addi %in_10, %in : i32
          linalg.yield %11 : i32
        } -> tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %10 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %5 : tensor<?x?xi32>
  }
}
