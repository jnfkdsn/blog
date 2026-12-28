#csr = #sparse_tensor.encoding<{ map = (i,j) -> (i : dense, j : compressed) }>
func.func @matvec(%a: tensor<3x5xf32, #csr>, %x: tensor<5xf32>,
                  %init: tensor<3xf32>) -> tensor<3xf32> {
  %r = linalg.generic {
    indexing_maps = [affine_map<(i,j) -> (i,j)>, affine_map<(i,j) -> (j)>,
                     affine_map<(i,j) -> (i)>],
    iterator_types = ["parallel","reduction"]
  } ins(%a, %x : tensor<3x5xf32, #csr>, tensor<5xf32>)
    outs(%init : tensor<3xf32>) {
    ^bb0(%v: f32, %w: f32, %acc: f32):
      %p = arith.mulf %v, %w : f32
      %s = arith.addf %acc, %p : f32
      linalg.yield %s : f32
  } -> tensor<3xf32>
  return %r : tensor<3xf32>
}

func.func @main() {
  %a = arith.constant dense<[[2.0, 0.0, 0.0, -1.0, 0.0],
                             [0.0, 0.0, 0.0,  0.0, 0.0],
                             [0.0, 4.0, 0.0,  0.0, 0.0]]> : tensor<3x5xf32>
  %x = arith.constant dense<[3.0, 5.0, 7.0, 11.0, 13.0]> : tensor<5xf32>
  %init = arith.constant dense<[1.0, 7.0, -2.0]> : tensor<3xf32>
  %s = sparse_tensor.convert %a : tensor<3x5xf32> to tensor<3x5xf32, #csr>
  sparse_tensor.print %s : tensor<3x5xf32, #csr>
  %y = func.call @matvec(%s, %x, %init)
      : (tensor<3x5xf32, #csr>, tensor<5xf32>, tensor<3xf32>) -> tensor<3xf32>
  %i = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  %v = vector.transfer_read %y[%i], %z : tensor<3xf32>, vector<3xf32>
  vector.print %v : vector<3xf32>
  bufferization.dealloc_tensor %s : tensor<3x5xf32, #csr>
  return
}
