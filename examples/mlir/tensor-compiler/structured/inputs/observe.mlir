// Exercise the value-level programs with scalar CPU entry points.
func.func @stripe_at(%i: index, %j: index) -> i32 {
  %a = arith.constant dense<[[0, 1], [10, 11]]> : tensor<2x2xi32>
  %b = arith.constant dense<[[2, 3, 4], [12, 13, 14]]> : tensor<2x3xi32>
  %x = func.call @join(%a, %b) : (tensor<2x2xi32>, tensor<2x3xi32>) -> tensor<2x5xi32>
  %y = func.call @stripe(%x) : (tensor<2x5xi32>) -> tensor<2x5xi32>
  %r = tensor.extract %y[%i, %j] : tensor<2x5xi32>
  return %r : i32
}

func.func @old_or_new(%pick: index, %v: i32) -> i32 {
  %x = arith.constant dense<[[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]> : tensor<2x5xi32>
  %d = tensor.cast %x : tensor<2x5xi32> to tensor<?x5xi32>
  %p, %q, %m = func.call @patch(%d, %v) : (tensor<?x5xi32>, i32) -> (i32, i32, index)
  %n = arith.index_cast %m : index to i32
  %t = tensor.from_elements %p, %q, %n : tensor<3xi32>
  %s = tensor.extract %t[%pick] : tensor<3xi32>
  return %s : i32
}

func.func @restored_at(%i: index, %j: index, %k: index) -> i32 {
  %a = arith.constant dense<[[[0,1,2], [3,4,5], [6,7,8]],
                              [[9,10,11], [12,13,14], [15,16,17]]]> : tensor<2x3x3xi32>
  %d = tensor.cast %a : tensor<2x3x3xi32> to tensor<?x3x3xi32>
  %y = func.call @restore(%d) : (tensor<?x3x3xi32>) -> tensor<?x3x3xi32>
  %r = tensor.extract %y[%i, %j, %k] : tensor<?x3x3xi32>
  return %r : i32
}
