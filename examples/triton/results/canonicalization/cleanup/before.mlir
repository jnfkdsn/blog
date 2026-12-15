module {
  tt.func @cleanup(%arg0: !tt.ptr<f32>) -> (!tt.ptr<f32>, !tt.ptr<f32>) {
    %c2_i32 = arith.constant 2 : i32
    %c3_i32 = arith.constant 3 : i32
    %c5_i32 = arith.constant 5 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.addi %c2_i32, %c3_i32 : i32
    %1 = tt.addptr %arg0, %0 : !tt.ptr<f32>, i32
    %2 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
    %3 = tt.addptr %2, %c0_i32 : !tt.ptr<f32>, i32
    tt.return %1, %3 : !tt.ptr<f32>, !tt.ptr<f32>
  }
}

