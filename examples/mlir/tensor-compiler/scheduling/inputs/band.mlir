#start = affine_map<(d0) -> (d0)>
#end = affine_map<(d0)[s0] -> (d0 + 3, s0)>
#inside = affine_set<(i, j)[n] : (i >= 0, j - i >= 0, i + 2 - j >= 0, n - 1 - j >= 0)>
func.func @band(%a: memref<?x?xi32>, %n: index, %x: i32) {
  affine.for %i = 0 to %n {
    affine.for %j = #start(%i) to min #end(%i)[%n] {
      affine.store %x, %a[%i, %j] : memref<?x?xi32>
    }
  }
  return
}
func.func @filter(%a: memref<?x?xi32>, %n: index, %x: i32) {
  affine.for %i = 0 to %n {
    affine.for %j = 0 to %n {
      affine.if #inside(%i, %j)[%n] {
        affine.store %x, %a[%i, %j] : memref<?x?xi32>
      }
    }
  }
  return
}
