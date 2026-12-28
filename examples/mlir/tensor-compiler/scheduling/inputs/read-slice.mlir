// Read column 1 of result 0 or 1. Add this observer only after scheduling.
func.func @read_slice(%which: i32) -> i32 attributes {llvm.emit_c_interface} {
  %a = arith.constant dense<0> : tensor<3x4xi32>
  %b = arith.constant dense<0> : tensor<4x5xi32>
  %c = arith.constant dense<[[0,1,2,3,4],[0,1,2,3,4],[0,1,2,3,4]]> : tensor<3x5xi32>
  %x, %y = func.call @slice(%a, %b, %c) :
      (tensor<3x4xi32>, tensor<4x5xi32>, tensor<3x5xi32>) -> (tensor<1x2xi32>, tensor<1x2xi32>)
  %i = arith.constant 0 : index
  %j = arith.constant 1 : index
  %v = tensor.extract %x[%i, %j] : tensor<1x2xi32>
  %w = tensor.extract %y[%i, %j] : tensor<1x2xi32>
  %zero = arith.constant 0 : i32
  %first = arith.cmpi eq, %which, %zero : i32
  %value = arith.select %first, %v, %w : i32
  return %value : i32
}
