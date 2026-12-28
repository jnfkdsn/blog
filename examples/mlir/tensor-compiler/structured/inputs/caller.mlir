// The host allocates independent dense buffers of the advertised sizes.
func.func @read_both(%a: memref<?x?xi32>, %b: memref<?x?xi32>,
                     %i: memref<?x?xi32>, %v: memref<?xi32>,
                     %u: memref<?x?xi32>, %w: memref<?x?xi32>)
                     attributes {llvm.emit_c_interface} {
  %lhs = bufferization.to_tensor %a restrict : memref<?x?xi32> to tensor<?x?xi32>
  %rhs = bufferization.to_tensor %b restrict : memref<?x?xi32> to tensor<?x?xi32>
  %init = bufferization.to_tensor %i restrict : memref<?x?xi32> to tensor<?x?xi32>
  %bias = bufferization.to_tensor %v restrict : memref<?xi32> to tensor<?xi32>
  %c, %z = func.call @both(%lhs, %rhs, %init, %bias)
      : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
     -> (tensor<?x?xi32>, tensor<?x?xi32>)
  bufferization.materialize_in_destination %c in restrict writable %u
      : (tensor<?x?xi32>, memref<?x?xi32>) -> ()
  bufferization.materialize_in_destination %z in restrict writable %w
      : (tensor<?x?xi32>, memref<?x?xi32>) -> ()
  return
}

func.func @read_last(%a: memref<?x?xi32>, %b: memref<?x?xi32>,
                     %i: memref<?x?xi32>, %v: memref<?xi32>,
                     %w: memref<?x?xi32>) attributes {llvm.emit_c_interface} {
  %lhs = bufferization.to_tensor %a restrict : memref<?x?xi32> to tensor<?x?xi32>
  %rhs = bufferization.to_tensor %b restrict : memref<?x?xi32> to tensor<?x?xi32>
  %init = bufferization.to_tensor %i restrict : memref<?x?xi32> to tensor<?x?xi32>
  %bias = bufferization.to_tensor %v restrict : memref<?xi32> to tensor<?xi32>
  %z = func.call @last(%lhs, %rhs, %init, %bias)
      : (tensor<?x?xi32>, tensor<?x?xi32>, tensor<?x?xi32>, tensor<?xi32>)
     -> tensor<?x?xi32>
  bufferization.materialize_in_destination %z in restrict writable %w
      : (tensor<?x?xi32>, memref<?x?xi32>) -> ()
  return
}
