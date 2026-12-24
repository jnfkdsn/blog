// y[i,k] starts at 10. Each j uses the same index in a, b, and w.
memref.global "private" constant @a : memref<2x3xi32> = dense<[[1, 2, 3], [0, 1, 1]]>
memref.global "private" constant @b : memref<3x2xi32> = dense<[[1, 0], [1, 1], [0, 1]]>
memref.global "private" constant @w : memref<3xi32> = dense<[2, 3, 5]>

func.func @main() {
  %a = memref.get_global @a : memref<2x3xi32>
  %b = memref.get_global @b : memref<3x2xi32>
  %w = memref.get_global @w : memref<3xi32>
  %y = memref.alloca() : memref<2x2xi32>
  %seed = arith.constant 10 : i32
  linalg.fill ins(%seed : i32) outs(%y : memref<2x2xi32>)
  linalg.generic {
    indexing_maps = [affine_map<(i,k,j) -> (i,j)>,
                     affine_map<(i,k,j) -> (j,k)>,
                     affine_map<(i,k,j) -> (j)>,
                     affine_map<(i,k,j) -> (i,k)>],
    iterator_types = ["parallel", "parallel", "reduction"]
  } ins(%a, %b, %w : memref<2x3xi32>, memref<3x2xi32>, memref<3xi32>)
    outs(%y : memref<2x2xi32>) {
  ^bb0(%x: i32, %z: i32, %weight: i32, %old: i32):
    %pair = arith.muli %x, %z : i32
    %term = arith.muli %pair, %weight : i32
    %new = arith.addi %old, %term : i32
    linalg.yield %new : i32
  }
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %two = arith.constant 2 : index
  scf.for %i = %zero to %two step %one {
    scf.for %k = %zero to %two step %one {
      %v = memref.load %y[%i, %k] : memref<2x2xi32>
      vector.print %v : i32
    }
  }
  return
}
