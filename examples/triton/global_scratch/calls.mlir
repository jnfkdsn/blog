module {
  tt.func private @helper(%x: i32) -> i32 attributes {noinline = true} {
    %a = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 100 : i32} : !tt.ptr<i32>
    tt.store %a, %x : !tt.ptr<i32>
    ttg.barrier global_read|global_write
    %v = tt.load %a {isVolatile = true} : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @caller(%out: !tt.ptr<i32>, %x: i32) {
    %b = ttg.global_scratch_alloc {alignment = 64 : i32, nbytes = 80 : i32} : !tt.ptr<i32>
    %v = tt.call @helper(%x) : (i32) -> i32
    %w = tt.call @helper(%v) : (i32) -> i32
    tt.store %b, %w : !tt.ptr<i32>
    ttg.barrier global_read|global_write
    %r = tt.load %b {isVolatile = true} : !tt.ptr<i32>
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}
