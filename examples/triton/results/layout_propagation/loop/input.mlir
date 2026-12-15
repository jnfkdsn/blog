#a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=2:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @loop(%x: tensor<128xi32,#a>, %n: i32) -> tensor<128xi32,#a> {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %ones = arith.constant dense<1> : tensor<128xi32,#b>
  %init = ttg.convert_layout %x : tensor<128xi32,#a> -> tensor<128xi32,#b>
  %result = scf.for %i = %zero to %n step %one iter_args(%acc = %init) -> tensor<128xi32,#b> : i32 {
    %next = arith.addi %acc, %ones : tensor<128xi32,#b>
    scf.yield %next : tensor<128xi32,#b>
  }
  %out = ttg.convert_layout %result : tensor<128xi32,#b> -> tensor<128xi32,#a>
  tt.return %out : tensor<128xi32,#a>
 }
}
