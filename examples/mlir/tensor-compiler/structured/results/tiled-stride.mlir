#map = affine_map<(d0) -> (-d0 + 988, 8)>
#map1 = affine_map<(d0, d1) -> (d0 * 2 + d1)>
#map2 = affine_map<(d0) -> (d0 * 2 - 1)>
module {
  func.func @conv(%arg0: tensor<1x1977x32xf32>, %arg1: tensor<3x32x64xf32>, %arg2: tensor<1x988x64xf32>) -> tensor<1x988x64xf32> {
    %c0 = arith.constant 0 : index
    %c988 = arith.constant 988 : index
    %c64 = arith.constant 64 : index
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %0 = scf.for %arg3 = %c0 to %c988 step %c8 iter_args(%arg4 = %arg2) -> (tensor<1x988x64xf32>) {
      %1 = scf.for %arg5 = %c0 to %c64 step %c32 iter_args(%arg6 = %arg4) -> (tensor<1x988x64xf32>) {
        %2 = scf.for %arg7 = %c0 to %c3 step %c1 iter_args(%arg8 = %arg6) -> (tensor<1x988x64xf32>) {
          %3 = scf.for %arg9 = %c0 to %c32 step %c8 iter_args(%arg10 = %arg8) -> (tensor<1x988x64xf32>) {
            %4 = affine.min #map(%arg3)
            %5 = affine.apply #map1(%arg3, %arg7)
            %6 = affine.apply #map2(%4)
            %extracted_slice = tensor.extract_slice %arg0[0, %5, %arg9] [1, %6, 8] [1, 1, 1] : tensor<1x1977x32xf32> to tensor<1x?x8xf32>
            %extracted_slice_0 = tensor.extract_slice %arg1[%arg7, %arg9, %arg5] [1, 8, 32] [1, 1, 1] : tensor<3x32x64xf32> to tensor<1x8x32xf32>
            %extracted_slice_1 = tensor.extract_slice %arg10[0, %arg3, %arg5] [1, %4, 32] [1, 1, 1] : tensor<1x988x64xf32> to tensor<1x?x32xf32>
            %7 = linalg.conv_1d_nwc_wcf {dilations = dense<1> : tensor<1xi64>, strides = dense<2> : tensor<1xi64>} ins(%extracted_slice, %extracted_slice_0 : tensor<1x?x8xf32>, tensor<1x8x32xf32>) outs(%extracted_slice_1 : tensor<1x?x32xf32>) -> tensor<1x?x32xf32>
            %inserted_slice = tensor.insert_slice %7 into %arg10[0, %arg3, %arg5] [1, %4, 32] [1, 1, 1] : tensor<1x?x32xf32> into tensor<1x988x64xf32>
            scf.yield %inserted_slice : tensor<1x988x64xf32>
          }
          scf.yield %3 : tensor<1x988x64xf32>
        }
        scf.yield %2 : tensor<1x988x64xf32>
      }
      scf.yield %1 : tensor<1x988x64xf32>
    }
    return %0 : tensor<1x988x64xf32>
  }
}
