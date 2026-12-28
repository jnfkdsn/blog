func.func @scale(%a: memref<8xi32>, %s: index) {
  affine.for %i = 0 to 4 {
    %v = affine.load %a[%i * symbol(%s)] : memref<8xi32>
    affine.store %v, %a[%i] : memref<8xi32>
  }
  return
}
