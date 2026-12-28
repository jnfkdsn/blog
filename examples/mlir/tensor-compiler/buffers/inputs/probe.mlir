// Append to the structured module for an end-to-end integer entry point.
func.func @probe() -> i32 {
  %a = arith.constant dense<[[1,2],[3,4]]> : tensor<2x2xi32>
  %b = arith.constant dense<[[2,0,-1],[1,3,2]]> : tensor<2x3xi32>
  %d = arith.constant dense<[[5,6,7],[8,9,10]]> : tensor<2x3xi32>
  %v = arith.constant dense<[10,-2,4]> : tensor<3xi32>
  %x = tensor.cast %a : tensor<2x2xi32> to tensor<?x?xi32>
  %y = tensor.cast %b : tensor<2x3xi32> to tensor<?x?xi32>
  %i = tensor.cast %d : tensor<2x3xi32> to tensor<?x?xi32>
  %j = tensor.cast %v : tensor<3xi32> to tensor<?xi32>
  %c, %z = func.call @both(%x,%y,%i,%j)
      : (tensor<?x?xi32>,tensor<?x?xi32>,tensor<?x?xi32>,tensor<?xi32>)
     -> (tensor<?x?xi32>,tensor<?x?xi32>)
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %l = tensor.extract %c[%one,%zero] : tensor<?x?xi32>
  %r = tensor.extract %z[%one,%zero] : tensor<?x?xi32>
  %ans = arith.addi %l, %r : i32
  return %ans : i32
}
