func.func @skip(%a: memref<8xi32>, %start: index) {
  affine.for %i = %start to 8 step 2 {
    %v = affine.load %a[%i - 1] : memref<8xi32>
    affine.store %v, %a[%i] : memref<8xi32>
  }
  return
}
