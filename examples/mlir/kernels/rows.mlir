// Common row reductions. Input X is read-only. Results use separate dense arrays.
func.func private @maximum(%x: memref<?x?xf32>, %i: index) -> f32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %n = memref.dim %x, %one : memref<?x?xf32>
  %lo = arith.constant 0xFF800000 : f32
  %hi = scf.for %j = %zero to %n step %one iter_args(%a = %lo) -> (f32) {
    %v = memref.load %x[%i, %j] : memref<?x?xf32>
    %b = arith.maxnumf %v, %a : f32
    scf.yield %b : f32
  }
  return %hi : f32
}

// Store the exponentials in row t of a real buffer (scratch, P, or E).
func.func private @save(%x: memref<?x?xf32>, %i: index,
                        %buf: memref<?x?xf32>, %t: index) -> f32 {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %n = memref.dim %x, %one : memref<?x?xf32>
  %m = func.call @maximum(%x, %i) : (memref<?x?xf32>, index) -> f32
  %init = arith.constant 0.0 : f32
  %s = scf.for %j = %zero to %n step %one iter_args(%a = %init) -> (f32) {
    %v = memref.load %x[%i, %j] : memref<?x?xf32>
    %d = arith.subf %v, %m : f32
    %e = math.exp %d : f32
    memref.store %e, %buf[%t, %j] : memref<?x?xf32>
    %b = arith.addf %a, %e : f32
    scf.yield %b : f32
  }
  return %s : f32
}

func.func private @normalize(%buf: memref<?x?xf32>, %t: index, %s: f32,
                             %p: memref<?x?xf32>, %i: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %n = memref.dim %p, %one : memref<?x?xf32>
  scf.for %j = %zero to %n step %one {
    %e = memref.load %buf[%t, %j] : memref<?x?xf32>
    %v = arith.divf %e, %s : f32
    memref.store %v, %p[%i, %j] : memref<?x?xf32>
  }
  return
}

func.func @scratch(%x: memref<?x?xf32>, %p: memref<?x?xf32>)
    attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %r = memref.dim %x, %zero : memref<?x?xf32>
  %n = memref.dim %x, %one : memref<?x?xf32>
  %row = memref.alloc(%one, %n) : memref<?x?xf32>
  scf.for %i = %zero to %r step %one {
    %s = func.call @save(%x, %i, %row, %zero)
        : (memref<?x?xf32>, index, memref<?x?xf32>, index) -> f32
    func.call @normalize(%row, %zero, %s, %p, %i)
        : (memref<?x?xf32>, index, f32, memref<?x?xf32>, index) -> ()
  }
  memref.dealloc %row : memref<?x?xf32>
  return
}

func.func @borrow(%x: memref<?x?xf32>, %p: memref<?x?xf32>)
    attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %r = memref.dim %x, %zero : memref<?x?xf32>
  scf.for %i = %zero to %r step %one {
    %s = func.call @save(%x, %i, %p, %i)
        : (memref<?x?xf32>, index, memref<?x?xf32>, index) -> f32
    func.call @normalize(%p, %i, %s, %p, %i)
        : (memref<?x?xf32>, index, f32, memref<?x?xf32>, index) -> ()
  }
  return
}

func.func @both(%x: memref<?x?xf32>, %p: memref<?x?xf32>, %e: memref<?x?xf32>)
    attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %r = memref.dim %x, %zero : memref<?x?xf32>
  scf.for %i = %zero to %r step %one {
    %s = func.call @save(%x, %i, %e, %i)
        : (memref<?x?xf32>, index, memref<?x?xf32>, index) -> f32
    func.call @normalize(%e, %i, %s, %p, %i)
        : (memref<?x?xf32>, index, f32, memref<?x?xf32>, index) -> ()
  }
  return
}

func.func @redo(%x: memref<?x?xf32>, %p: memref<?x?xf32>)
    attributes {llvm.emit_c_interface} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %init = arith.constant 0.0 : f32
  %r = memref.dim %x, %zero : memref<?x?xf32>
  %n = memref.dim %x, %one : memref<?x?xf32>
  scf.for %i = %zero to %r step %one {
    %m = func.call @maximum(%x, %i) : (memref<?x?xf32>, index) -> f32
    %s = scf.for %j = %zero to %n step %one iter_args(%a = %init) -> (f32) {
      %v = memref.load %x[%i, %j] : memref<?x?xf32>
      %d = arith.subf %v, %m : f32
      %e = math.exp %d : f32
      %b = arith.addf %a, %e : f32
      scf.yield %b : f32
    }
    scf.for %j = %zero to %n step %one {
      %v = memref.load %x[%i, %j] : memref<?x?xf32>
      %d = arith.subf %v, %m : f32
      %e = math.exp %d : f32
      %y = arith.divf %e, %s : f32
      memref.store %y, %p[%i, %j] : memref<?x?xf32>
    }
  }
  return
}
