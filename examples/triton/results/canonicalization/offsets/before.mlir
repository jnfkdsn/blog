module {
  tt.func @positive(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
    %c10_i32 = arith.constant 10 : i32
    %c15_i32 = arith.constant 15 : i32
    %0 = tt.addptr %arg0, %c10_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %c15_i32 : !tt.ptr<f32>, i32
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @negative(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
    %c-10_i32 = arith.constant -10 : i32
    %c3_i32 = arith.constant 3 : i32
    %0 = tt.addptr %arg0, %c-10_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %c3_i32 : !tt.ptr<f32>, i32
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @overflow(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
    %c2147483647_i32 = arith.constant 2147483647 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tt.addptr %arg0, %c2147483647_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %c1_i32 : !tt.ptr<f32>, i32
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @different_types(%arg0: !tt.ptr<f32>) -> !tt.ptr<f32> {
    %c1_i32 = arith.constant 1 : i32
    %c2_i64 = arith.constant 2 : i64
    %0 = tt.addptr %arg0, %c1_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %c2_i64 : !tt.ptr<f32>, i64
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @dynamic_i32(%arg0: !tt.ptr<f32>, %arg1: i32, %arg2: i32) -> !tt.ptr<f32> {
    %0 = tt.addptr %arg0, %arg1 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %arg2 : !tt.ptr<f32>, i32
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @dynamic_i64(%arg0: !tt.ptr<f32>, %arg1: i64, %arg2: i64) -> !tt.ptr<f32> {
    %0 = tt.addptr %arg0, %arg1 : !tt.ptr<f32>, i64
    %1 = tt.addptr %0, %arg2 : !tt.ptr<f32>, i64
    tt.return %1 : !tt.ptr<f32>
  }
  tt.func @shared_inner(%arg0: !tt.ptr<f32>) -> (!tt.ptr<f32>, !tt.ptr<f32>) {
    %c10_i32 = arith.constant 10 : i32
    %c15_i32 = arith.constant 15 : i32
    %0 = tt.addptr %arg0, %c10_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %0, %c15_i32 : !tt.ptr<f32>, i32
    tt.return %0, %1 : !tt.ptr<f32>, !tt.ptr<f32>
  }
}

