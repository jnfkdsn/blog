// original  in-block=1 uses(y)=1
// inserted  in-block=1 uses(y)=3
// rewired   in-block=1 uses(y)=2
// detached  in-block=0 uses(y)=2
// restored  in-block=1 uses(y)=2
// before-return=1 def-before-user=1
module {
  func.func @double_next(%arg0: i32) -> i32 {
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.addi %arg0, %c1_i32 : i32
    %1 = arith.addi %0, %0 : i32
    return %1 : i32
  }
}
