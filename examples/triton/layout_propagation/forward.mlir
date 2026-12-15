// One CTA computes Y = X + 1 for a contiguous 32x2 f32 tensor.
// X and Y are distinct allocations of at least 64 elements, aligned to 16 bytes.
#src = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [16, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=1:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @forward(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
  %src_i = tt.make_range {start=0:i32, end=32:i32} : tensor<32xi32, #ttg.slice<{dim=1,parent=#src}>>
  %src_j = tt.make_range {start=0:i32, end=2:i32} : tensor<2xi32, #ttg.slice<{dim=0,parent=#src}>>
  %src_i1 = tt.expand_dims %src_i {axis=1:i32} : tensor<32xi32, #ttg.slice<{dim=1,parent=#src}>> -> tensor<32x1xi32, #src>
  %src_j1 = tt.expand_dims %src_j {axis=0:i32} : tensor<2xi32, #ttg.slice<{dim=0,parent=#src}>> -> tensor<1x2xi32, #src>
  %src_rows = tt.broadcast %src_i1 : tensor<32x1xi32, #src> -> tensor<32x2xi32, #src>
  %src_cols = tt.broadcast %src_j1 : tensor<1x2xi32, #src> -> tensor<32x2xi32, #src>
  %src_stride = arith.constant dense<2> : tensor<32x2xi32, #src>
  %src_scaled = arith.muli %src_rows, %src_stride : tensor<32x2xi32, #src>
  %src_offset = arith.addi %src_scaled, %src_cols : tensor<32x2xi32, #src>
  %src_base = tt.splat %x : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #src>
  %src_ptr = tt.addptr %src_base, %src_offset : tensor<32x2x!tt.ptr<f32>, #src>, tensor<32x2xi32, #src>
  %v = tt.load %src_ptr : tensor<32x2x!tt.ptr<f32>, #src>
  %converted = ttg.convert_layout %v : tensor<32x2xf32, #src> -> tensor<32x2xf32, #dst>
  %one = arith.constant dense<1.0> : tensor<32x2xf32, #dst>
  %sum = arith.addf %converted, %one : tensor<32x2xf32, #dst>
  %back = ttg.convert_layout %sum : tensor<32x2xf32, #dst> -> tensor<32x2xf32, #src>
  %ybase = tt.splat %y : !tt.ptr<f32> -> tensor<32x2x!tt.ptr<f32>, #src>
  %yptr = tt.addptr %ybase, %src_offset : tensor<32x2x!tt.ptr<f32>, #src>, tensor<32x2xi32, #src>
  tt.store %yptr, %back : tensor<32x2x!tt.ptr<f32>, #src>
  tt.return
 }
}
