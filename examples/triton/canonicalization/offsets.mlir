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

 tt.func @dynamic_i32(%p: !tt.ptr<f32>, %a: i32, %b: i32) -> !tt.ptr<f32> {
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %r : !tt.ptr<f32>
 }
 tt.func @dynamic_i64(%p: !tt.ptr<f32>, %a: i64, %b: i64) -> !tt.ptr<f32> {
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i64
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i64
  tt.return %r : !tt.ptr<f32>
 }
 tt.func @shared_inner(%p: !tt.ptr<f32>) -> (!tt.ptr<f32>,!tt.ptr<f32>) {
  %a=arith.constant 10 : i32
  %b=arith.constant 15 : i32
  %q=tt.addptr %p, %a : !tt.ptr<f32>, i32
  %r=tt.addptr %q, %b : !tt.ptr<f32>, i32
  tt.return %q,%r : !tt.ptr<f32>,!tt.ptr<f32>
 }
}
