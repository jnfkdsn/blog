// The scalar condition is assumed uniform across the CTA. Analysis-only inputs.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @branch_local(%x: tensor<128xf32, #reg>, %y: tensor<128xf32, #reg>, %cond: i1) -> tensor<128xf32, #reg> {
    %r = scf.if %cond -> tensor<128xf32, #reg> {
      %a = ttg.local_alloc %x : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %u = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %u : tensor<128xf32, #reg>
    } else {
      %b = ttg.local_alloc %y : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %v = ttg.local_load %b : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %v : tensor<128xf32, #reg>
    }
    tt.return %r : tensor<128xf32, #reg>
  }
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @branch_hoisted(%x: tensor<128xf32, #reg>, %y: tensor<128xf32, #reg>, %cond: i1) -> tensor<128xf32, #reg> {
    %a = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %r = scf.if %cond -> tensor<128xf32, #reg> {
      ttg.local_store %x, %a : tensor<128xf32, #reg> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %u = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %u : tensor<128xf32, #reg>
    } else {
      ttg.local_store %y, %b : tensor<128xf32, #reg> -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %v = ttg.local_load %b : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      scf.yield %v : tensor<128xf32, #reg>
    }
    tt.return %r : tensor<128xf32, #reg>
  }
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @loop_external(%x: tensor<128xf32, #reg>, %y: tensor<128xf32, #reg>, %n: index) -> tensor<128xf32, #reg> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : tensor<128xf32, #reg>
    %a = ttg.local_alloc %x : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> tensor<128xf32, #reg> {
      %u = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      %b = ttg.local_alloc %y : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %v = ttg.local_load %b : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      %uv = arith.addf %u, %v : tensor<128xf32, #reg>
      %next = arith.addf %acc, %uv : tensor<128xf32, #reg>
      scf.yield %next : tensor<128xf32, #reg>
    }
    tt.return %r : tensor<128xf32, #reg>
  }
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#reg = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @loop_local(%x: tensor<128xf32, #reg>, %y: tensor<128xf32, #reg>, %n: index) -> tensor<128xf32, #reg> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<0.0> : tensor<128xf32, #reg>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %zero) -> tensor<128xf32, #reg> {
      %a = ttg.local_alloc %x : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %u = ttg.local_load %a : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      %b = ttg.local_alloc %y : (tensor<128xf32, #reg>) -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
      %v = ttg.local_load %b : !ttg.memdesc<128xf32, #shared, #smem, mutable> -> tensor<128xf32, #reg>
      %uv = arith.addf %u, %v : tensor<128xf32, #reg>
      %next = arith.addf %acc, %uv : tensor<128xf32, #reg>
      scf.yield %next : tensor<128xf32, #reg>
    }
    tt.return %r : tensor<128xf32, #reg>
  }
}
