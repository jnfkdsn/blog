// Shape and tiling question adapted from Vasilache et al. (2022), Fig. 4.
// Keep the initial tensor explicit; it may be zero-filled by the caller.
func.func @conv(%x: tensor<1x990x32xf32>, %f: tensor<3x32x64xf32>,
                %init: tensor<1x988x64xf32>) -> tensor<1x988x64xf32> {
  %r = linalg.conv_1d_nwc_wcf {
      dilations = dense<1> : tensor<1xi64>, strides = dense<1> : tensor<1xi64>
    } ins(%x, %f : tensor<1x990x32xf32>, tensor<3x32x64xf32>)
      outs(%init : tensor<1x988x64xf32>) -> tensor<1x988x64xf32>
  return %r : tensor<1x988x64xf32>
}
