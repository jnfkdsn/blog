// Y has ceil(N/256)*256 elements; X has N valid elements.
// Each launched CTA stores a full output tile; masked-off loads produce -7.
#layout = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:89"} {
  tt.func public @copy(%x: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 8 : i32}) {
    %pid = tt.get_program_id x : i32
    %block = arith.constant 256 : i32
    %start = arith.muli %pid, %block : i32
    %startv = tt.splat %start : i32 -> tensor<256xi32, #layout>
    %range = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #layout>
    %i = arith.addi %startv, %range : tensor<256xi32, #layout>
    %nv = tt.splat %n : i32 -> tensor<256xi32, #layout>
    %mask = arith.cmpi slt, %i, %nv : tensor<256xi32, #layout>
    %xb = tt.splat %x : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #layout>
    %xp = tt.addptr %xb, %i : tensor<256x!tt.ptr<f16>, #layout>, tensor<256xi32, #layout>
    %other = arith.constant dense<-7.0> : tensor<256xf16, #layout>
    %v = tt.load %xp, %mask, %other : tensor<256x!tt.ptr<f16>, #layout>
    %yb = tt.splat %y : !tt.ptr<f16> -> tensor<256x!tt.ptr<f16>, #layout>
    %yp = tt.addptr %yb, %i : tensor<256x!tt.ptr<f16>, #layout>, tensor<256xi32, #layout>
    tt.store %yp, %v : tensor<256x!tt.ptr<f16>, #layout>
    tt.return
  }
}
