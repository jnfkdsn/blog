// Same 2 by 3 rectangles. In each row of blocks, visit the right block first.
#left = affine_map<(b) -> (3 - b*3)>
#right = affine_map<(b) -> (6 - b*3)>
#row = affine_map<(a) -> (a)>
#bottom = affine_map<(a) -> (a + 2)>
func.func @wave(%a: memref<5x7xi32>) attributes {llvm.emit_c_interface} {
  %one = arith.constant 1 : i32
  affine.for %ii = 1 to 5 step 2 {
    affine.for %b = 0 to 2 {
      affine.for %i = #row(%ii) to #bottom(%ii) {
        affine.for %j = #left(%b) to #right(%b) {
          %v = affine.load %a[%i - 1, %j + 1] : memref<5x7xi32>
          %r = arith.addi %v, %one : i32
          affine.store %r, %a[%i, %j] : memref<5x7xi32>
        }
      }
    }
  }
  return
}
