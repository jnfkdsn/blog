func.func @dot(%a: memref<2x3xf32>, %b: memref<3x5xf32>, %y: memref<2x5xf32>) attributes {llvm.emit_c_interface} {
  %lo = arith.constant 0 : index
  %step = arith.constant 1 : index
  %rows = arith.constant 2 : index
  %cols = arith.constant 5 : index
  %threads = arith.constant 8 : index
  %zero = arith.constant 0.0 : f32
  scf.parallel (%i) = (%lo) to (%rows) step (%step) {
    scf.parallel (%j) = (%lo) to (%threads) step (%step) {
      %valid = arith.cmpi ult, %j, %cols : index
      scf.if %valid {
        %k = arith.constant 3 : index
        %r = scf.for %p = %lo to %k step %step iter_args(%sum = %zero) -> f32 {
          %x = memref.load %a[%i, %p] : memref<2x3xf32>
          %w = memref.load %b[%p, %j] : memref<3x5xf32>
          %v = arith.mulf %x, %w : f32
          %s = arith.addf %sum, %v : f32
          scf.yield %s : f32
        }
        memref.store %r, %y[%i, %j] : memref<2x5xf32>
      }
      scf.reduce
    }
    scf.reduce
  }
  return
}
