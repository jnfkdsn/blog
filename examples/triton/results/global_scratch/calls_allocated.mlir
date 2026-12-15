module attributes {ttg.global_scratch_memory_alignment = 64 : i32, ttg.global_scratch_memory_size = 384 : i32, ttg.profile_scratch_memory_alignment = 1 : i32, ttg.profile_scratch_memory_size = 0 : i32} {
  tt.func private @helper(%arg0: i32) -> i32 attributes {noinline = true, ttg.global_scratch_memory_alignment = 64 : i32, ttg.global_scratch_memory_size = 128 : i32, ttg.profile_scratch_memory_alignment = 1 : i32, ttg.profile_scratch_memory_size = 0 : i32} {
    %0 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 100 : i32, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i32>
    tt.store %0, %arg0 : !tt.ptr<i32>
    ttg.barrier global_read|global_write
    %1 = tt.load %0 {isVolatile = true} : !tt.ptr<i32>
    tt.return %1 : i32
  }
  tt.func public @caller(%arg0: !tt.ptr<i32>, %arg1: i32) attributes {ttg.global_scratch_memory_alignment = 64 : i32, ttg.global_scratch_memory_size = 384 : i32, ttg.profile_scratch_memory_alignment = 1 : i32, ttg.profile_scratch_memory_size = 0 : i32} {
    %0 = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 80 : i32, ttg.global_scratch_memory_offset = 0 : i32} : !tt.ptr<i32>
    %1 = tt.call @helper(%arg1) {ttg.global_scratch_memory_offset = 128 : i32} : (i32) -> i32
    %2 = tt.call @helper(%1) {ttg.global_scratch_memory_offset = 256 : i32} : (i32) -> i32
    tt.store %0, %2 : !tt.ptr<i32>
    ttg.barrier global_read|global_write
    %3 = tt.load %0 {isVolatile = true} : !tt.ptr<i32>
    tt.store %arg0, %3 : !tt.ptr<i32>
    tt.return
  }
}

