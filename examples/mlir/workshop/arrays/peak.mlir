// Independent starting point: the caller lends two separate objects.
// The seed may be overwritten. The returned scalar is the specified answer.
#read = affine_map<(i) -> (i)>
#acc  = affine_map<(i) -> ()>
module {
  func.func @peak(%values: memref<?xi32, strided<[1], offset: ?>>, %seed: memref<i32>) -> i32 {
    %v = bufferization.to_tensor %values restrict : memref<?xi32, strided<[1], offset: ?>> to tensor<?xi32>
    %s = bufferization.to_tensor %seed restrict writable : memref<i32> to tensor<i32>
    %p = linalg.generic {
      indexing_maps = [#read, #acc], iterator_types = ["reduction"]
    } ins(%v : tensor<?xi32>) outs(%s : tensor<i32>) {
    ^bb0(%x: i32, %old: i32):
      %next = arith.maxsi %x, %old : i32
      linalg.yield %next : i32
    } -> tensor<i32>
    %answer = tensor.extract %p[] : tensor<i32>
    return %answer : i32
  }
}
