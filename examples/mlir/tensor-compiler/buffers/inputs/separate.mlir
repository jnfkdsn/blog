// Replacement for the bias addition in @both. The original SSA names come
// from chapter 37's structural IR. The old target element is never read.
    %m = tensor.dim %4, %c0 : tensor<?x?xi32>
    %n = tensor.dim %4, %c1 : tensor<?x?xi32>
    %empty = tensor.empty(%m,%n) : tensor<?x?xi32>
    %5 = linalg.generic {indexing_maps = [#map, #map1, #map1],
        iterator_types = ["parallel", "parallel"]}
        ins(%arg3,%4 : tensor<?xi32>,tensor<?x?xi32>)
        outs(%empty : tensor<?x?xi32>) {
    ^bb0(%bias: i32, %value: i32, %unused: i32):
      %sum = arith.addi %value, %bias : i32
      linalg.yield %sum : i32
    } -> tensor<?x?xi32>
