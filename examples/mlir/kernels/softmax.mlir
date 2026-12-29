func.func @whole(%input: memref<?x?xf32>, %output: memref<?x?xf32>)
    attributes {llvm.emit_c_interface} {
  %x = bufferization.to_tensor %input restrict : memref<?x?xf32> to tensor<?x?xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %rows = tensor.dim %x, %c0 : tensor<?x?xf32>
  %cols = tensor.dim %x, %c1 : tensor<?x?xf32>
  %empty = tensor.empty(%rows, %cols) : tensor<?x?xf32>
  %p = linalg.softmax dimension(1) ins(%x : tensor<?x?xf32>)
       outs(%empty : tensor<?x?xf32>) -> tensor<?x?xf32>
  bufferization.materialize_in_destination %p in restrict writable %output
      : (tensor<?x?xf32>, memref<?x?xf32>) -> ()
  return
}
