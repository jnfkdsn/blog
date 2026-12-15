// Y has ceil(N/128)*128 elements; X has N valid elements.
// Each launched CTA stores a full output tile; masked-off loads produce -7.
#layout = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func public @copy(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 4 : i32}) {
    %pid = tt.get_program_id x : i32
    %block = arith.constant 128 : i32
    %start = arith.muli %pid, %block : i32
    %startv = tt.splat %start : i32 -> tensor<128xi32, #layout>
    %range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #layout>
    %i = arith.addi %startv, %range : tensor<128xi32, #layout>
    %nv = tt.splat %n : i32 -> tensor<128xi32, #layout>
    %mask = arith.cmpi slt, %i, %nv : tensor<128xi32, #layout>
    %xb = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %xp = tt.addptr %xb, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    %other = arith.constant dense<-7.0> : tensor<128xf32, #layout>
    %v = tt.load %xp, %mask, %other evictionPolicy = evict_last : tensor<128x!tt.ptr<f32>, #layout>
    %yb = tt.splat %y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #layout>
    %yp = tt.addptr %yb, %i : tensor<128x!tt.ptr<f32>, #layout>, tensor<128xi32, #layout>
    tt.store %yp, %v : tensor<128x!tt.ptr<f32>, #layout>
    tt.return
  }
}
