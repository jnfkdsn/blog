module {
  tt.func @cleanup(%arg0: !tt.ptr<f32>) -> (!tt.ptr<f32>, !tt.ptr<f32>) {
    %c5_i32 = arith.constant 5 : i32
    %0 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
    %1 = tt.addptr %arg0, %c5_i32 : !tt.ptr<f32>, i32
    tt.return %0, %1 : !tt.ptr<f32>, !tt.ptr<f32>
  }
}

