module {
 tt.func @same_mask(%p: tensor<8x!tt.ptr<f32>>, %c: i1) -> tensor<8xf32> {
  %mask=tt.splat %c : i1 -> tensor<8xi1>
  %zero=arith.constant dense<0.0> : tensor<8xf32>
  %one=arith.constant dense<1.0> : tensor<8xf32>
  %v=tt.load %p, %mask, %zero : tensor<8x!tt.ptr<f32>>
  %r=arith.select %c, %v, %one : tensor<8xf32>
  tt.return %r : tensor<8xf32>
 }
 tt.func @different_mask(%p: tensor<8x!tt.ptr<f32>>, %c: i1, %d: i1) -> tensor<8xf32> {
  %mask=tt.splat %c : i1 -> tensor<8xi1>
  %zero=arith.constant dense<0.0> : tensor<8xf32>
  %one=arith.constant dense<1.0> : tensor<8xf32>
  %v=tt.load %p, %mask, %zero : tensor<8x!tt.ptr<f32>>
  %r=arith.select %d, %v, %one : tensor<8xf32>
  tt.return %r : tensor<8xf32>
 }
}
