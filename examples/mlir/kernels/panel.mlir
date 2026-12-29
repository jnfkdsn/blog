// A single 2 x 4 output panel. C initially holds the seed. All arrays are disjoint.
func.func @plain(%a: memref<2x?xf32>, %b: memref<?x4xf32>, %c: memref<2x4xf32>)
    attributes {llvm.emit_c_interface} {
  linalg.matmul ins(%a, %b : memref<2x?xf32>, memref<?x4xf32>) outs(%c : memref<2x4xf32>)
  return
}

func.func private @step(%a: memref<2x?xf32>, %i: index, %k: index,
                        %row: vector<4xf32>, %acc: vector<4xf32>) -> vector<4xf32> {
  %f = memref.load %a[%i, %k] : memref<2x?xf32>
  %s = vector.splat %f : vector<4xf32>
  %prod = arith.mulf %s, %row : vector<4xf32>
  %new = arith.addf %acc, %prod : vector<4xf32>
  return %new : vector<4xf32>
}

func.func @single(%a: memref<2x?xf32>, %b: memref<?x4xf32>, %c: memref<2x4xf32>)
    attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %two = arith.constant 2 : index
  %len = memref.dim %a, %o : memref<2x?xf32>
  scf.for %i = %z to %two step %o {
    %seed = vector.load %c[%i, %z] : memref<2x4xf32>, vector<4xf32>
    %out = scf.for %base = %z to %len step %two iter_args(%p = %seed) -> (vector<4xf32>) {
      %limit = arith.addi %base, %two : index
      %end = arith.minui %limit, %len : index
      %part = scf.for %k = %base to %end step %o iter_args(%x = %p) -> (vector<4xf32>) {
        %row = vector.load %b[%k, %z] : memref<?x4xf32>, vector<4xf32>
        %u = func.call @step(%a, %i, %k, %row, %x)
            : (memref<2x?xf32>, index, index, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
        scf.yield %u : vector<4xf32>
      }
      scf.yield %part : vector<4xf32>
    }
    vector.store %out, %c[%i, %z] : memref<2x4xf32>, vector<4xf32>
  }
  return
}

func.func @pair(%a: memref<2x?xf32>, %b: memref<?x4xf32>, %c: memref<2x4xf32>)
    attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %two = arith.constant 2 : index
  %len = memref.dim %a, %o : memref<2x?xf32>
  %l = vector.load %c[%z, %z] : memref<2x4xf32>, vector<4xf32>
  %h = vector.load %c[%o, %z] : memref<2x4xf32>, vector<4xf32>
  %out:2 = scf.for %base = %z to %len step %two
      iter_args(%p = %l, %q = %h) -> (vector<4xf32>, vector<4xf32>) {
    %limit = arith.addi %base, %two : index
    %end = arith.minui %limit, %len : index
    %part:2 = scf.for %k = %base to %end step %o
        iter_args(%x = %p, %y = %q) -> (vector<4xf32>, vector<4xf32>) {
      %row = vector.load %b[%k, %z] : memref<?x4xf32>, vector<4xf32>
      %u = func.call @step(%a, %z, %k, %row, %x)
          : (memref<2x?xf32>, index, index, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
      %v = func.call @step(%a, %o, %k, %row, %y)
          : (memref<2x?xf32>, index, index, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
      scf.yield %u, %v : vector<4xf32>, vector<4xf32>
    }
    scf.yield %part#0, %part#1 : vector<4xf32>, vector<4xf32>
  }
  vector.store %out#0, %c[%z, %z] : memref<2x4xf32>, vector<4xf32>
  vector.store %out#1, %c[%o, %z] : memref<2x4xf32>, vector<4xf32>
  return
}

// B is supplied transposed. Restore the same logical row for the very same update.
func.func @columns(%a: memref<2x?xf32>, %b: memref<4x?xf32>, %c: memref<2x4xf32>)
    attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %o = arith.constant 1 : index
  %two = arith.constant 2 : index
  %len = memref.dim %a, %o : memref<2x?xf32>
  %three = arith.constant 3 : index
  %l = vector.load %c[%z, %z] : memref<2x4xf32>, vector<4xf32>
  %h = vector.load %c[%o, %z] : memref<2x4xf32>, vector<4xf32>
  %out:2 = scf.for %base = %z to %len step %two
      iter_args(%p = %l, %q = %h) -> (vector<4xf32>, vector<4xf32>) {
    %limit = arith.addi %base, %two : index
    %end = arith.minui %limit, %len : index
    %part:2 = scf.for %k = %base to %end step %o
        iter_args(%x = %p, %y = %q) -> (vector<4xf32>, vector<4xf32>) {
      %b0 = memref.load %b[%z, %k] : memref<4x?xf32>
      %b1 = memref.load %b[%o, %k] : memref<4x?xf32>
      %b2 = memref.load %b[%two, %k] : memref<4x?xf32>
      %b3 = memref.load %b[%three, %k] : memref<4x?xf32>
      %row = vector.from_elements %b0, %b1, %b2, %b3 : vector<4xf32>
      %u = func.call @step(%a, %z, %k, %row, %x)
          : (memref<2x?xf32>, index, index, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
      %v = func.call @step(%a, %o, %k, %row, %y)
          : (memref<2x?xf32>, index, index, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
      scf.yield %u, %v : vector<4xf32>, vector<4xf32>
    }
    scf.yield %part#0, %part#1 : vector<4xf32>, vector<4xf32>
  }
  vector.store %out#0, %c[%z, %z] : memref<2x4xf32>, vector<4xf32>
  vector.store %out#1, %c[%o, %z] : memref<2x4xf32>, vector<4xf32>
  return
}
