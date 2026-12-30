// An intentionally small common input. No target annotations or transfers.
func.func @post(%a: memref<2x5xf32>, %b: memref<5xf32>, %y: memref<2x5xf32>)
    attributes {llvm.emit_c_interface} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c5 = arith.constant 5 : index
  %c8 = arith.constant 8 : index
  %zero = arith.constant 0.0 : f32
  scf.parallel (%i) = (%c0) to (%c2) step (%c1) {
    scf.parallel (%j) = (%c0) to (%c8) step (%c1) {
      %valid = arith.cmpi ult, %j, %c5 : index
      scf.if %valid {
        %x = memref.load %a[%i, %j] : memref<2x5xf32>
        %b0 = memref.load %b[%j] : memref<5xf32>
        %z = arith.addf %x, %b0 : f32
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
