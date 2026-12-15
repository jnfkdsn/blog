module {
  tt.func @repeated(%p: !tt.ptr<f32>) -> (f32,f32) {
    %a = tt.load %p : !tt.ptr<f32>
    %b = tt.load %p : !tt.ptr<f32>
    tt.return %a,%b : f32,f32
  }
  tt.func @intervening_store(%p: !tt.ptr<f32>) -> (f32,f32) {
    %seven = arith.constant 7.0 : f32
    %a = tt.load %p : !tt.ptr<f32>
    tt.store %p, %seven : !tt.ptr<f32>
    %b = tt.load %p : !tt.ptr<f32>
    tt.return %a,%b : f32,f32
  }
  tt.func @possible_alias(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) -> (f32,f32) {
    %seven = arith.constant 7.0 : f32
    %a = tt.load %p : !tt.ptr<f32>
    tt.store %q, %seven : !tt.ptr<f32>
    %b = tt.load %p : !tt.ptr<f32>
    tt.return %a,%b : f32,f32
  }
  tt.func @volatile_reads(%p: !tt.ptr<f32>) -> (f32,f32) {
    %a = tt.load %p {isVolatile = true} : !tt.ptr<f32>
    %b = tt.load %p {isVolatile = true} : !tt.ptr<f32>
    tt.return %a,%b : f32,f32
  }
  tt.func @dead_values(%p: !tt.ptr<f32>, %n:i32) {
    %z = arith.constant 0 : i32
    %unused = arith.addi %n, %z : i32
    %unused_read = tt.load %p : !tt.ptr<f32>
    %seven = arith.constant 7.0 : f32
    tt.store %p, %seven : !tt.ptr<f32>
    tt.return
  }
}
