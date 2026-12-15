module {
  tt.func @repeated(%arg0: !tt.ptr<f32>) -> (f32, f32) {
    %0 = tt.load %arg0 : !tt.ptr<f32>
    %1 = tt.load %arg0 : !tt.ptr<f32>
    tt.return %0, %1 : f32, f32
  }
  tt.func @intervening_store(%arg0: !tt.ptr<f32>) -> (f32, f32) {
    %cst = arith.constant 7.000000e+00 : f32
    %0 = tt.load %arg0 : !tt.ptr<f32>
    tt.store %arg0, %cst : !tt.ptr<f32>
    %1 = tt.load %arg0 : !tt.ptr<f32>
    tt.return %0, %1 : f32, f32
  }
  tt.func @possible_alias(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) -> (f32, f32) {
    %cst = arith.constant 7.000000e+00 : f32
    %0 = tt.load %arg0 : !tt.ptr<f32>
    tt.store %arg1, %cst : !tt.ptr<f32>
    %1 = tt.load %arg0 : !tt.ptr<f32>
    tt.return %0, %1 : f32, f32
  }
  tt.func @volatile_reads(%arg0: !tt.ptr<f32>) -> (f32, f32) {
    %0 = tt.load %arg0 {isVolatile = true} : !tt.ptr<f32>
    %1 = tt.load %arg0 {isVolatile = true} : !tt.ptr<f32>
    tt.return %0, %1 : f32, f32
  }
  tt.func @dead_values(%arg0: !tt.ptr<f32>, %arg1: i32) {
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.addi %arg1, %c0_i32 : i32
    %1 = tt.load %arg0 : !tt.ptr<f32>
    %cst = arith.constant 7.000000e+00 : f32
    tt.store %arg0, %cst : !tt.ptr<f32>
    tt.return
  }
}

