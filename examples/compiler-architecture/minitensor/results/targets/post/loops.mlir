func.func @post(%a: memref<2x5xf32>, %b: memref<5xf32>, %y: memref<2x5xf32>) attributes {llvm.emit_c_interface} {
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
        %c = memref.load %a[%i, %j] : memref<2x5xf32>
        %bias = memref.load %b[%j] : memref<5xf32>
        %z = arith.addf %c, %bias : f32
        %neg = arith.cmpf olt, %z, %zero : f32
        %r = arith.select %neg, %zero, %z : f32
        memref.store %r, %y[%i, %j] : memref<2x5xf32>
      }
      scf.reduce
    }
    scf.reduce
  }
  return
}
