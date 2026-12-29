func.func @gate(%enabled: i1, %x: tensor<7xi32>, %flag: memref<i32>) -> tensor<7xi32> {
  %lo = arith.constant -4 : i32
  %hi = arith.constant 99 : i32
  %y = scf.if %enabled -> tensor<7xi32> {
    // optional effect
    %z = linalg.generic {
      indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>],
      iterator_types = ["parallel"]
    } ins(%x : tensor<7xi32>) outs(%x : tensor<7xi32>) {
    ^bb0(%v: i32, %unused: i32):
      %a = arith.maxsi %v, %lo : i32
      %b = arith.minsi %a, %hi : i32
      linalg.yield %b : i32
    } -> tensor<7xi32>
    scf.yield %z : tensor<7xi32>
  } else {
    scf.yield %x : tensor<7xi32>
  }
  return %y : tensor<7xi32>
}
