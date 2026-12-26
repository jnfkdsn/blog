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
