func.func @point(%x: tensor<?x?xf32> {bufferization.writable = false}) -> tensor<?x?xf32> {
  %r = my.add_one %x : tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}
