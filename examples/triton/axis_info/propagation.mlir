// Small integer programs used to observe transfer, join and loop facts.
tt.func @arithmetic(%pid: i32) {
  %eight = arith.constant 8 : i32
  %base = arith.muli %pid, %eight : i32
  %bases = tt.splat %base : i32 -> tensor<8xi32>
  %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %sum = arith.addi %bases, %range : tensor<8xi32>
  %ones = arith.constant dense<1> : tensor<8xi32>
  %shifted = arith.addi %sum, %ones : tensor<8xi32>
  %twice = arith.addi %range, %range : tensor<8xi32>
  %twos = arith.constant dense<2> : tensor<8xi32>
  %strided = arith.muli %range, %twos : tensor<8xi32>
  %odd = tt.make_range {start = 1 : i32, end = 9 : i32} : tensor<8xi32>
  %odd_twice = arith.addi %odd, %odd : tensor<8xi32>
  tt.return
}

// Contract for a: each aligned pair is consecutive, each pair starts at a
// multiple of 4. Example: [0,1,4,5]. The condition selects the entire tensor.
tt.func @merge(%a: tensor<4xi32> {tt.contiguity = 2 : i32, tt.divisibility = 4 : i32}, %choose: i1) {
  %b = tt.make_range {start = 16 : i32, end = 20 : i32} : tensor<4xi32>
  %selected = arith.select %choose, %a, %b : tensor<4xi32>
  %joined = scf.if %choose -> tensor<4xi32> {
    scf.yield %a : tensor<4xi32>
  } else {
    scf.yield %b : tensor<4xi32>
  }
  tt.return
}

tt.func @loop(%count: index) {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %init = tt.make_range {start = 16 : i32, end = 24 : i32} : tensor<8xi32>
  %step = arith.constant dense<8> : tensor<8xi32>
  %final = scf.for %iv = %zero to %count step %one iter_args(%v = %init) -> tensor<8xi32> {
    %next = arith.addi %v, %step : tensor<8xi32>
    scf.yield %next : tensor<8xi32>
  }
  tt.return
}

tt.func @two_axes() {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %j = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %i1 = tt.expand_dims %i {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %j1 = tt.expand_dims %j {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %rows = tt.broadcast %i1 : tensor<8x1xi32> -> tensor<8x16xi32>
  %cols = tt.broadcast %j1 : tensor<1x16xi32> -> tensor<8x16xi32>
  %stride = arith.constant dense<16> : tensor<8x16xi32>
  %row_offsets = arith.muli %rows, %stride : tensor<8x16xi32>
  %offsets = arith.addi %row_offsets, %cols : tensor<8x16xi32>
  tt.return
}
