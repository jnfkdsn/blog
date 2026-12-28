// Caller promises that %b has 1 or 2 rows. See native.py for the check.
func.func @row_call(%a: memref<2x3xf32>, %b: memref<?x3xf32>,
                    %out: memref<2x3xf32>) attributes {llvm.emit_c_interface} {
  %x = bufferization.to_tensor %a restrict : memref<2x3xf32> to tensor<2x3xf32>
  %y = bufferization.to_tensor %b restrict : memref<?x3xf32> to tensor<?x3xf32>
  %s = func.call @rows(%x, %y) : (tensor<2x3xf32>, tensor<?x3xf32>) -> tensor<2x3xf32>
  bufferization.materialize_in_destination %s in restrict writable %out
      : (tensor<2x3xf32>, memref<2x3xf32>) -> ()
  return
}
