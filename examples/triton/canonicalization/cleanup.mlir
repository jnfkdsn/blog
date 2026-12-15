module {
 tt.func @cleanup(%p: !tt.ptr<f32>) -> (!tt.ptr<f32>,!tt.ptr<f32>) {
  %a=arith.constant 2 : i32
  %b=arith.constant 3 : i32
  %five=arith.constant 5 : i32
  %zero=arith.constant 0 : i32
  %sum=arith.addi %a,%b : i32
  %q=tt.addptr %p,%sum : !tt.ptr<f32>,i32
  %r=tt.addptr %p,%five : !tt.ptr<f32>,i32
  %s=tt.addptr %r,%zero : !tt.ptr<f32>,i32
  tt.return %q,%s : !tt.ptr<f32>,!tt.ptr<f32>
 }
}
