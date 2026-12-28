// Controlled experiment: prechecked compatible shapes, no overflow.
// Neither result promises to return the pre-bias product.
func.func @orders(%a: tensor<?x?xi32>, %b: tensor<?x?xi32>,
                  %init: tensor<?x?xi32> {bufferization.writable = false},
                  %bias: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
  %start = linalg.generic {
      indexing_maps = [affine_map<(i,j) -> (j)>, affine_map<(i,j) -> (i,j)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%bias : tensor<?xi32>) outs(%init : tensor<?x?xi32>) {
    ^bb0(%d: i32, %v: i32):
      %s = arith.addi %v, %d : i32
      linalg.yield %s : i32
    } -> tensor<?x?xi32>
  %before = linalg.matmul ins(%a, %b : tensor<?x?xi32>, tensor<?x?xi32>)
                         outs(%start : tensor<?x?xi32>) -> tensor<?x?xi32>
  %inside = linalg.generic {
      indexing_maps = [affine_map<(i,j,k) -> (i,k)>, affine_map<(i,j,k) -> (k,j)>,
                       affine_map<(i,j,k) -> (j)>, affine_map<(i,j,k) -> (i,j)>],
      iterator_types = ["parallel", "parallel", "reduction"]
    } ins(%a, %b, %bias : tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
      outs(%init : tensor<?x?xi32>) {
    ^bb0(%x: i32, %y: i32, %d: i32, %v: i32):
      %p = arith.muli %x, %y : i32
      %r = arith.addi %v, %p : i32
      %s = arith.addi %r, %d : i32
      linalg.yield %s : i32
    } -> tensor<?x?xi32>
  return %before, %inside : tensor<?x?xi32>, tensor<?x?xi32>
}
