module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:89", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @publish_once(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: !tt.ptr<i32>) attributes {noinline = false} {
    %c63_i32 = arith.constant 63 : i32
    %c37_i32 = arith.constant 37 : i32
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    %c-2_i32 = arith.constant -2 : i32
    %c-1_i32 = arith.constant -1 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.cmpi eq, %0, %c63_i32 : i32
    scf.if %1 {
      tt.store %arg0, %c37_i32 : !tt.ptr<i32>
      %2 = tt.atomic_rmw exch, release, gpu, %arg1, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      %3 = tt.addptr %arg2, %0 : !tt.ptr<i32>, i32
      tt.store %3, %c-2_i32 : !tt.ptr<i32>
    } else {
      %2 = tt.atomic_cas acquire, gpu, %arg1, %c1_i32, %c1_i32 : (!tt.ptr<i32>, i32, i32) -> i32
      %3 = arith.cmpi eq, %2, %c1_i32 : i32
      scf.if %3 {
        %4 = tt.load %arg0 : !tt.ptr<i32>
        %5 = tt.addptr %arg2, %0 : !tt.ptr<i32>, i32
        tt.store %5, %4 : !tt.ptr<i32>
      } else {
        %4 = tt.addptr %arg2, %0 : !tt.ptr<i32>, i32
        tt.store %4, %c-1_i32 : !tt.ptr<i32>
      }
    }
    tt.return
  }
}
