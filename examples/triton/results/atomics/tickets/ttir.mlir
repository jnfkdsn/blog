module {
  tt.func public @tickets(%arg0: !tt.ptr<i32>, %arg1: !tt.ptr<i32>, %arg2: i32) attributes {noinline = false} {
    %c1_i32 = arith.constant 1 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.cmpi slt, %0, %arg2 : i32
    %2 = tt.atomic_rmw add, relaxed, gpu, %arg0, %c1_i32, %1 : (!tt.ptr<i32>, i32, i1) -> i32
    %3 = tt.addptr %arg1, %0 : !tt.ptr<i32>, i32
    tt.store %3, %2, %1 : !tt.ptr<i32>
    tt.return
  }
}
