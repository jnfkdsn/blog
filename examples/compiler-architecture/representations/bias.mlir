func.func @row(%x: memref<2x2xf32>, %b: memref<2xf32>, %y: memref<2x2xf32>)
    attributes {llvm.emit_c_interface} {
  linalg.generic {
    indexing_maps = [affine_map<(i,j) -> (i,j)>,
                     affine_map<(i,j) -> (i)>,
                     affine_map<(i,j) -> (i,j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%x, %b : memref<2x2xf32>, memref<2xf32>) outs(%y : memref<2x2xf32>) {
  ^bb0(%a: f32, %v: f32, %old: f32):
    %s = arith.addf %a, %v : f32
    linalg.yield %s : f32
  }
  return
}

func.func @column(%x: memref<2x2xf32>, %b: memref<2xf32>, %y: memref<2x2xf32>)
    attributes {llvm.emit_c_interface} {
  linalg.generic {
    indexing_maps = [affine_map<(i,j) -> (i,j)>,
                     affine_map<(i,j) -> (j)>,
                     affine_map<(i,j) -> (i,j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%x, %b : memref<2x2xf32>, memref<2xf32>) outs(%y : memref<2x2xf32>) {
  ^bb0(%a: f32, %v: f32, %old: f32):
    %s = arith.addf %a, %v : f32
    linalg.yield %s : f32
  }
  return
}
