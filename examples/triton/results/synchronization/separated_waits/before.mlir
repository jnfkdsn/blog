#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func public @exchange(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %old: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %new: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32) {
    %pid = tt.get_program_id x : i32
    %c128 = arith.constant 128 : i32
    %base = arith.muli %pid, %c128 : i32
    %ids = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #a>
    %baseA = tt.splat %base : i32 -> tensor<128xi32, #a>
    %i = arith.addi %ids, %baseA : tensor<128xi32, #a>
    %na = tt.splat %n : i32 -> tensor<128xi32, #a>
    %mask = arith.cmpi slt, %i, %na : tensor<128xi32, #a>
    %xp = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #a>
    %ptr = tt.addptr %xp, %i : tensor<128x!tt.ptr<f32>, #a>, tensor<128xi32, #a>
    %zero = arith.constant dense<0.0> : tensor<128xf32, #a>
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    %token = ttg.async_copy_global_to_local %ptr, %shared mask %mask other %zero : tensor<128x!tt.ptr<f32>, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    ttg.async_commit_group
    ttg.async_wait {num = 1 : i32}
    %v = tt.load %ptr, %mask, %zero : tensor<128x!tt.ptr<f32>, #a>
    ttg.async_wait {num = 0 : i32}
    %u = ttg.local_load %shared : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
    %seven = arith.constant dense<7.0> : tensor<128xf32, #a>
    ttg.local_store %seven, %shared : tensor<128xf32, #a> -> !ttg.memdesc<128xf32, #s, #smem, mutable>
    %w = ttg.local_load %shared : !ttg.memdesc<128xf32, #s, #smem, mutable> -> tensor<128xf32, #b>
    %idsB = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #b>
    %baseB = tt.splat %base : i32 -> tensor<128xi32, #b>
    %j = arith.addi %idsB, %baseB : tensor<128xi32, #b>
    %nb = tt.splat %n : i32 -> tensor<128xi32, #b>
    %maskB = arith.cmpi slt, %j, %nb : tensor<128xi32, #b>
    %op = tt.splat %old : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #b>
    %np = tt.splat %new : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #b>
    %oq = tt.addptr %op, %j : tensor<128x!tt.ptr<f32>, #b>, tensor<128xi32, #b>
    %nq = tt.addptr %np, %j : tensor<128x!tt.ptr<f32>, #b>, tensor<128xi32, #b>
    tt.store %oq, %u, %maskB : tensor<128x!tt.ptr<f32>, #b>
    tt.store %nq, %w, %maskB : tensor<128x!tt.ptr<f32>, #b>
    tt.return
  }
}
