#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#reg = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#reg2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.num-ctas" = 1 : i32, ttg.target = "cuda:89"} {
  tt.func @regions(%x: tensor<32x64xf32, #reg>, %y: tensor<32x64xf32, #reg2>) attributes {test.print_all_used_regions} {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf32, #shared, #smem, mutable>
    %p = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
    %q = ttg.memdesc_subslice %a [32, 0] : !ttg.memdesc<64x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
    ttg.local_store %x, %p : tensor<32x64xf32, #reg> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
    ttg.local_store %y, %q : tensor<32x64xf32, #reg2> -> !ttg.memdesc<32x64xf32, #shared, #smem, mutable, 64x64>
    tt.return
  }
}
