func.func @keep(%x: vector<2x3xi32>, %v: vector<3xi32>) -> vector<2x3xi32> {
  %r = vector.insert %v, %x[1] : vector<3xi32> into vector<2x3xi32>
  return %r : vector<2x3xi32>
}
func.func @reshape(%x: vector<2x3xi32>) -> vector<3x2xi32> {
  %r = vector.shape_cast %x : vector<2x3xi32> to vector<3x2xi32>
  return %r : vector<3x2xi32>
}
func.func @turn(%x: vector<2x3xi32>) -> vector<3x2xi32> {
  %r = vector.transpose %x, [1, 0] : vector<2x3xi32> to vector<3x2xi32>
  return %r : vector<3x2xi32>
}
