#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @shared_fragment(%a: tensor<32x32xf16, #blocked>, %b: tensor<32x32xf16, #dotB>, %n: i32) -> (tensor<32x32xf32, #mma>, tensor<32x32xf16, #dotA>) {
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %fragment = ttg.convert_layout %a : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #dotA>
    %result = scf.for %k = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<32x32xf32, #mma>) : i32 {
      %next = tt.dot %fragment, %b, %acc : tensor<32x32xf16, #dotA> * tensor<32x32xf16, #dotB> -> tensor<32x32xf32, #mma>
      scf.yield %next : tensor<32x32xf32, #mma>
    }
    tt.return %result, %fragment : tensor<32x32xf32, #mma>, tensor<32x32xf16, #dotA>
  }
}
