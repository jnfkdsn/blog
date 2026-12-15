// Copy X[u+0] to Y[u+0], u=128*pid+j, u<N.
// Both allocations hold at least N+0 f32 elements, aligned to 16 bytes.
// N is nonnegative and a multiple of 16; indices fit signed i32.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:89"} {
  tt.func public @copy(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %n: i32 {tt.divisibility = 16 : i32}) {
    %pid = tt.get_program_id x : i32
    %block = arith.constant 128 : i32
    %start = arith.muli %pid, %block : i32
    %starts = tt.splat %start : i32 -> tensor<128xi32, #blocked>
    %j = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #blocked>
    %u = arith.addi %starts, %j : tensor<128xi32, #blocked>
    %shift = arith.constant dense<0> : tensor<128xi32, #blocked>
    %offset = arith.addi %u, %shift : tensor<128xi32, #blocked>
    %xs = tt.splat %x : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %ys = tt.splat %y : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked>
    %xp = tt.addptr %xs, %offset : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %yp = tt.addptr %ys, %offset : tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<128xi32, #blocked>
    %mask = arith.cmpi slt, %u, %ns : tensor<128xi32, #blocked>
    %zero = arith.constant dense<0.0> : tensor<128xf32, #blocked>
    %value = tt.load %xp, %mask, %zero : tensor<128x!tt.ptr<f32>, #blocked>
    tt.store %yp, %value, %mask : tensor<128x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
