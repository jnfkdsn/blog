// Consecutive pointer increments. Check exact count per function in validate_course.py.
module {
 tt.func @positive(%p: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %a=arith.constant 10 : i32
  %b=arith.constant 15 : i32
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %r : !tt.ptr<f32>
 }
 tt.func @negative(%p: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %a=arith.constant -10 : i32
  %b=arith.constant 3 : i32
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %r : !tt.ptr<f32>
 }
 tt.func @overflow(%p: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %a=arith.constant 2147483647 : i32
  %b=arith.constant 1 : i32
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %r : !tt.ptr<f32>
 }
 tt.func @different_types(%p: !tt.ptr<f32>) -> !tt.ptr<f32> {
  %a=arith.constant 1 : i32
  %b=arith.constant 2 : i64
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i64
  tt.return %r : !tt.ptr<f32>
 }
}
