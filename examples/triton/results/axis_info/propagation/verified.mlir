module {
  tt.func @arithmetic(%arg0: i32) {
    %c8_i32 = arith.constant 8 : i32
    %0 = arith.muli %arg0, %c8_i32 : i32
    %1 = tt.splat %0 : i32 -> tensor<8xi32>
    %2 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %3 = arith.addi %1, %2 : tensor<8xi32>
    %cst = arith.constant dense<1> : tensor<8xi32>
    %4 = arith.addi %3, %cst : tensor<8xi32>
    %5 = arith.addi %2, %2 : tensor<8xi32>
    %cst_0 = arith.constant dense<2> : tensor<8xi32>
    %6 = arith.muli %2, %cst_0 : tensor<8xi32>
    %7 = tt.make_range {end = 9 : i32, start = 1 : i32} : tensor<8xi32>
    %8 = arith.addi %7, %7 : tensor<8xi32>
    tt.return
  }
  tt.func @merge(%arg0: tensor<4xi32> {tt.contiguity = 2 : i32, tt.divisibility = 4 : i32}, %arg1: i1) {
    %0 = tt.make_range {end = 20 : i32, start = 16 : i32} : tensor<4xi32>
    %1 = arith.select %arg1, %arg0, %0 : tensor<4xi32>
    %2 = scf.if %arg1 -> (tensor<4xi32>) {
      scf.yield %arg0 : tensor<4xi32>
    } else {
      scf.yield %0 : tensor<4xi32>
    }
    tt.return
  }
  tt.func @loop(%arg0: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %0 = tt.make_range {end = 24 : i32, start = 16 : i32} : tensor<8xi32>
    %cst = arith.constant dense<8> : tensor<8xi32>
    %1 = scf.for %arg1 = %c0 to %arg0 step %c1 iter_args(%arg2 = %0) -> (tensor<8xi32>) {
      %2 = arith.addi %arg2, %cst : tensor<8xi32>
      scf.yield %2 : tensor<8xi32>
    }
    tt.return
  }
  tt.func @two_axes() {
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32>
    %2 = tt.expand_dims %0 {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
    %3 = tt.expand_dims %1 {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %4 = tt.broadcast %2 : tensor<8x1xi32> -> tensor<8x16xi32>
    %5 = tt.broadcast %3 : tensor<1x16xi32> -> tensor<8x16xi32>
    %cst = arith.constant dense<16> : tensor<8x16xi32>
    %6 = arith.muli %4, %cst : tensor<8x16xi32>
    %7 = arith.addi %6, %5 : tensor<8x16xi32>
    tt.return
  }
}

