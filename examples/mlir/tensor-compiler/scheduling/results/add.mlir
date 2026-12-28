#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
module {
  func.func @point(%arg0: tensor<?x?xf32> {bufferization.writable = false}) -> tensor<?x?xf32> {
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xf32>
    %dim_0 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
    %0 = tensor.empty(%dim, %dim_0) : tensor<?x?xf32>
    %1 = scf.for %arg1 = %c0 to %dim step %c2 iter_args(%arg2 = %0) -> (tensor<?x?xf32>) {
      %2 = scf.for %arg3 = %c0 to %dim_0 step %c3 iter_args(%arg4 = %arg2) -> (tensor<?x?xf32>) {
        %3 = affine.min #map(%arg1)[%dim]
        %4 = affine.min #map1(%arg3)[%dim_0]
        %extracted_slice = tensor.extract_slice %arg0[%arg1, %arg3] [%3, %4] [1, 1] : tensor<?x?xf32> to tensor<?x?xf32>
        %5 = my.add_one %extracted_slice : tensor<?x?xf32>
        %inserted_slice = tensor.insert_slice %5 into %arg4[%arg1, %arg3] [%3, %4] [1, 1] : tensor<?x?xf32> into tensor<?x?xf32>
        scf.yield %inserted_slice : tensor<?x?xf32>
      }
      scf.yield %2 : tensor<?x?xf32>
    }
    return %1 : tensor<?x?xf32>
  }
}
