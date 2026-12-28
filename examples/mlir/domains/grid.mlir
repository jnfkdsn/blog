!grid = !quant.uniform<u8:f32, 0.25:128>
!columns = !quant.uniform<u8:f32:1, {0.25:128,0.5:120,0.125:100}>

func.func @encode(%x: f32) -> !grid {
  %q = quant.qcast %x : f32 to !grid
  return %q : !grid
}
func.func @bits(%x: !grid) -> i8 {
  %q = quant.scast %x : !grid to i8
  return %q : i8
}
func.func @decode(%q: !grid) -> f32 {
  %x = quant.dcast %q : !grid to f32
  return %x : f32
}
func.func @read_columns(%q: tensor<2x3x!columns>) -> tensor<2x3xf32> {
  %x = quant.dcast %q : tensor<2x3x!columns> to tensor<2x3xf32>
  return %x : tensor<2x3xf32>
}
