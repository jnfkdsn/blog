module {
  tt.func @add(%x: tensor<1024xf32>, %y: tensor<1024xf32>) -> tensor<1024xf32> {
    %r = arith.addf %x, %y : tensor<1024xf32>
    tt.return %r : tensor<1024xf32>
  }
  tt.func @row_sum(%x: tensor<4x32xf32>) -> tensor<4xf32> {
    %s = "tt.reduce"(%x) ({
    ^bb0(%a: f32, %b: f32):
      %r = arith.addf %a, %b : f32
      tt.reduce.return %r : f32
    }) {axis = 1 : i32} : (tensor<4x32xf32>) -> tensor<4xf32>
    tt.return %s : tensor<4xf32>
  }
  tt.func @row_indices() -> tensor<4x32xi32> {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %d = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %b = tt.broadcast %d : tensor<4x1xi32> -> tensor<4x32xi32>
    tt.return %b : tensor<4x32xi32>
  }
}
