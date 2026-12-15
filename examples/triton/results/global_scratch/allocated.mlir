module attributes {ttg.global_scratch_memory_alignment = 64 : i32, ttg.global_scratch_memory_size = 256 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.profile_scratch_memory_alignment = 1 : i32, ttg.profile_scratch_memory_size = 0 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scratch(%arg0: !tt.ptr<i32>) attributes {ttg.global_scratch_memory_alignment = 64 : i32, ttg.global_scratch_memory_size = 256 : i32, ttg.profile_scratch_memory_alignment = 1 : i32, ttg.profile_scratch_memory_size = 0 : i32} {
    %0 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 100 : i32, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i32>
    %1 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 80 : i32, ttg.global_scratch_memory_offset = 128 : i32} : !tt.ptr<i32>
    %2 = tt.get_program_id x : i32
    %3 = tt.get_program_id y : i32
    %4 = tt.get_program_id z : i32
    %5 = tt.get_num_programs x : i32
    %6 = tt.get_num_programs y : i32
    %7 = arith.muli %4, %6 : i32
    %8 = arith.addi %3, %7 : i32
    %9 = arith.muli %8, %5 : i32
    %10 = arith.addi %2, %9 : i32
    %c10_i32 = arith.constant 10 : i32
    %c100_i32 = arith.constant 100 : i32
    %11 = arith.addi %10, %c10_i32 : i32
    %12 = arith.addi %10, %c100_i32 : i32
    tt.store %0, %11 : !tt.ptr<i32>
    tt.store %1, %12 : !tt.ptr<i32>
    ttg.barrier global_read|global_write
    %13 = tt.load %0 {isVolatile = true} : !tt.ptr<i32>
    %14 = tt.load %1 {isVolatile = true} : !tt.ptr<i32>
    %15 = arith.addi %13, %14 : i32
    %16 = tt.addptr %arg0, %10 : !tt.ptr<i32>, i32
    tt.store %16, %15 : !tt.ptr<i32>
    tt.return
  }
}

