module {
  func.func @encode(%arg0: f32) -> i8 {
    %0 = quant.qcast %arg0 : f32 to !quant.uniform<u8:f32, 2.500000e-01:128>
    %1 = quant.scast %0 : !quant.uniform<u8:f32, 2.500000e-01:128> to i8
    return %1 : i8
  }
  func.func @bits(%arg0: i8) -> i8 {
    %0 = quant.scast %arg0 : i8 to !quant.uniform<u8:f32, 2.500000e-01:128>
    %1 = quant.scast %0 : !quant.uniform<u8:f32, 2.500000e-01:128> to i8
    return %1 : i8
  }
  func.func @decode(%arg0: i8) -> f32 {
    %0 = quant.scast %arg0 : i8 to !quant.uniform<u8:f32, 2.500000e-01:128>
    %1 = quant.dcast %0 : !quant.uniform<u8:f32, 2.500000e-01:128> to f32
    return %1 : f32
  }
  func.func @read_columns(%arg0: tensor<2x3xi8>) -> tensor<2x3xf32> {
    %0 = quant.scast %arg0 : tensor<2x3xi8> to tensor<2x3x!quant.uniform<u8:f32:1, {2.500000e-01:128,5.000000e-01:120,1.250000e-01:100}>>
    %1 = quant.dcast %0 : tensor<2x3x!quant.uniform<u8:f32:1, {2.500000e-01:128,5.000000e-01:120,1.250000e-01:100}>> to tensor<2x3xf32>
    return %1 : tensor<2x3xf32>
  }
}
