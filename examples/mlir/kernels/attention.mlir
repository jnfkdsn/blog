// One head, query/key width 4, value width 2. Row i sees j < limit[i] with keep[j] = 1.
// Fill workspace [w, 0:end-begin] with scores or -inf and return the block maximum.
func.func private @scores(%q: memref<?x4xf32>, %k: memref<?x4xf32>,
                          %keep: memref<?xi8>, %limit: memref<?xi32>, %i: index,
                          %begin: index, %end: index, %work: memref<?x?xf32>, %w: index) -> f32 {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %four = arith.constant 4 : index
  %scale = arith.constant 0.5 : f32
  %zero = arith.constant 0.0 : f32
  %off = arith.constant 0 : i8
  %lo = arith.constant 0xFF800000 : f32
  %cut = memref.load %limit[%i] : memref<?xi32>
  %n = arith.index_cast %cut : i32 to index
  %m = scf.for %j = %begin to %end step %one iter_args(%best = %lo) -> (f32) {
    %past = arith.cmpi ult, %j, %n : index
    %flag = memref.load %keep[%j] : memref<?xi8>
    %hit = arith.cmpi ne, %flag, %off : i8
    %ok = arith.andi %past, %hit : i1
    %s = scf.if %ok -> (f32) {
      %sum = scf.for %t = %z to %four step %one iter_args(%a = %zero) -> (f32) {
        %x = memref.load %q[%i, %t] : memref<?x4xf32>
        %y = memref.load %k[%j, %t] : memref<?x4xf32>
        %p = arith.mulf %x, %y : f32
        %b = arith.addf %a, %p : f32
        scf.yield %b : f32
      }
      %scaled = arith.mulf %sum, %scale : f32
      scf.yield %scaled : f32
    } else {
      scf.yield %lo : f32
    }
    %lane = arith.subi %j, %begin : index
    memref.store %s, %work[%w, %lane] : memref<?x?xf32>
    %next = arith.maxnumf %best, %s : f32
    scf.yield %next : f32
  }
  return %m : f32
}

// P first holds scores, then exponentials and finally probabilities.
func.func @table(%q: memref<?x4xf32>, %k: memref<?x4xf32>, %v: memref<?x2xf32>,
                 %keep: memref<?xi8>, %limit: memref<?xi32>, %o: memref<?x2xf32>,
                 %p: memref<?x?xf32>) attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %lo = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %empty = arith.constant dense<0.0> : vector<2xf32>
  %rows = memref.dim %q, %z : memref<?x4xf32>
  %n = memref.dim %k, %z : memref<?x4xf32>
  scf.for %i = %z to %rows step %one {
    %m = func.call @scores(%q, %k, %keep, %limit, %i, %z, %n, %p, %i)
        : (memref<?x4xf32>, memref<?x4xf32>, memref<?xi8>, memref<?xi32>, index,
           index, index, memref<?x?xf32>, index) -> f32
    %active = arith.cmpf ogt, %m, %lo : f32
    scf.if %active {
      %d = scf.for %j = %z to %n step %one iter_args(%a = %zero) -> (f32) {
        %s = memref.load %p[%i, %j] : memref<?x?xf32>
        %shift = arith.subf %s, %m : f32
        %e = math.exp %shift : f32
        memref.store %e, %p[%i, %j] : memref<?x?xf32>
        %b = arith.addf %a, %e : f32
        scf.yield %b : f32
      }
      scf.for %j = %z to %n step %one {
        %e = memref.load %p[%i, %j] : memref<?x?xf32>
        %prob = arith.divf %e, %d : f32
        memref.store %prob, %p[%i, %j] : memref<?x?xf32>
      }
    } else {
      scf.for %j = %z to %n step %one {
        memref.store %zero, %p[%i, %j] : memref<?x?xf32>
      }
    }
  }
  scf.for %i = %z to %rows step %one {
    %out = scf.for %j = %z to %n step %one iter_args(%u = %empty) -> (vector<2xf32>) {
      %a = memref.load %p[%i, %j] : memref<?x?xf32>
      %b = vector.splat %a : vector<2xf32>
      %val = vector.load %v[%j, %z] : memref<?x2xf32>, vector<2xf32>
      %prod = arith.mulf %b, %val : vector<2xf32>
      %next = arith.addf %u, %prod : vector<2xf32>
      scf.yield %next : vector<2xf32>
    }
    vector.store %out, %o[%i, %z] : memref<?x2xf32>, vector<2xf32>
  }
  return
}

func.func @full(%q: memref<?x4xf32>, %k: memref<?x4xf32>, %v: memref<?x2xf32>,
                %keep: memref<?xi8>, %limit: memref<?xi32>, %o: memref<?x2xf32>)
    attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %rows = memref.dim %q, %z : memref<?x4xf32>
  %n = memref.dim %k, %z : memref<?x4xf32>
  %p = memref.alloc(%rows, %n) : memref<?x?xf32>
  func.call @table(%q, %k, %v, %keep, %limit, %o, %p)
      : (memref<?x4xf32>, memref<?x4xf32>, memref<?x2xf32>, memref<?xi8>,
         memref<?xi32>, memref<?x2xf32>, memref<?x?xf32>) -> ()
  memref.dealloc %p : memref<?x?xf32>
  return
}

func.func @stream(%q: memref<?x4xf32>, %k: memref<?x4xf32>, %v: memref<?x2xf32>,
                  %keep: memref<?xi8>, %limit: memref<?xi32>, %o: memref<?x2xf32>,
                  %width: index) attributes {llvm.emit_c_interface} {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %lo = arith.constant 0xFF800000 : f32
  %zero = arith.constant 0.0 : f32
  %empty = arith.constant dense<0.0> : vector<2xf32>
  %rows = memref.dim %q, %z : memref<?x4xf32>
  %n = memref.dim %k, %z : memref<?x4xf32>
  %tile = memref.alloc(%one, %width) : memref<?x?xf32>
  scf.for %i = %z to %rows step %one {
    %last:3 = scf.for %base = %z to %n step %width
        iter_args(%m = %lo, %d = %zero, %u = %empty) -> (f32, f32, vector<2xf32>) {
      %stop = arith.addi %base, %width : index
      %end = arith.minui %stop, %n : index
      %peak = func.call @scores(%q, %k, %keep, %limit, %i, %base, %end, %tile, %z)
          : (memref<?x4xf32>, memref<?x4xf32>, memref<?xi8>, memref<?xi32>, index,
             index, index, memref<?x?xf32>, index) -> f32
      %active = arith.cmpf ogt, %peak, %lo : f32
      %next:3 = scf.if %active -> (f32, f32, vector<2xf32>) {
        %top = arith.maxnumf %m, %peak : f32
        %delta = arith.subf %m, %top : f32
        %alpha = math.exp %delta : f32
        %a = vector.splat %alpha : vector<2xf32>
        %oldD = arith.mulf %d, %alpha : f32
        %oldU = arith.mulf %u, %a : vector<2xf32>
        %sum:2 = scf.for %j = %base to %end step %one
            iter_args(%r = %oldD, %s = %oldU) -> (f32, vector<2xf32>) {
          %lane = arith.subi %j, %base : index
          %score = memref.load %tile[%z, %lane] : memref<?x?xf32>
          %shift = arith.subf %score, %top : f32
          %e = math.exp %shift : f32
          %w = vector.splat %e : vector<2xf32>
          %val = vector.load %v[%j, %z] : memref<?x2xf32>, vector<2xf32>
          %prod = arith.mulf %w, %val : vector<2xf32>
          %add = arith.addf %s, %prod : vector<2xf32>
          %plus = arith.addf %r, %e : f32
          scf.yield %plus, %add : f32, vector<2xf32>
        }
        scf.yield %top, %sum#0, %sum#1 : f32, f32, vector<2xf32>
      } else {
        scf.yield %m, %d, %u : f32, f32, vector<2xf32>
      }
      scf.yield %next#0, %next#1, %next#2 : f32, f32, vector<2xf32>
    }
    %ok = arith.cmpf ogt, %last#1, %zero : f32
    %out = scf.if %ok -> (vector<2xf32>) {
      %den = vector.splat %last#1 : vector<2xf32>
      %y = arith.divf %last#2, %den : vector<2xf32>
      scf.yield %y : vector<2xf32>
    } else {
      scf.yield %empty : vector<2xf32>
    }
    vector.store %out, %o[%i, %z] : memref<?x2xf32>, vector<2xf32>
  }
  memref.dealloc %tile : memref<?x?xf32>
  return
}
