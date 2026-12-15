module {
  tt.func public @copy8(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32) {
    %j = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %nb = tt.splat %n : i32 -> tensor<8xi32>
    %mask = arith.cmpi slt, %j, %nb : tensor<8xi32>
    %xb = tt.splat %x : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %xp = tt.addptr %xb, %j : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %zero = arith.constant dense<0.0> : tensor<8xf32>
    %v = tt.load %xp, %mask, %zero : tensor<8x!tt.ptr<f32>>
    %yb = tt.splat %y : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %yp = tt.addptr %yb, %j : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %yp, %v, %mask : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
