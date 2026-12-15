// One CTA copies a contiguous 16x16 f32 tensor from X to Y.
// X and Y are distinct allocations of at least 256 elements, aligned to 16 bytes.
#src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#dst = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 1], order = [0, 1]}>
module attributes {"ttg.num-ctas"=1:i32, "ttg.num-warps"=1:i32, "ttg.threads-per-warp"=32:i32, "ttg.target"="cuda:89"} {
 tt.func public @warp_shared(%x: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
  %src_i = tt.make_range {start=0:i32, end=16:i32} : tensor<16xi32, #ttg.slice<{dim=1,parent=#src}>>
  %src_j = tt.make_range {start=0:i32, end=16:i32} : tensor<16xi32, #ttg.slice<{dim=0,parent=#src}>>
  %src_i1 = tt.expand_dims %src_i {axis=1:i32} : tensor<16xi32, #ttg.slice<{dim=1,parent=#src}>> -> tensor<16x1xi32, #src>
  %src_j1 = tt.expand_dims %src_j {axis=0:i32} : tensor<16xi32, #ttg.slice<{dim=0,parent=#src}>> -> tensor<1x16xi32, #src>
  %src_rows = tt.broadcast %src_i1 : tensor<16x1xi32, #src> -> tensor<16x16xi32, #src>
  %src_cols = tt.broadcast %src_j1 : tensor<1x16xi32, #src> -> tensor<16x16xi32, #src>
  %src_stride = arith.constant dense<16> : tensor<16x16xi32, #src>
  %src_scaled = arith.muli %src_rows, %src_stride : tensor<16x16xi32, #src>
  %src_offset = arith.addi %src_scaled, %src_cols : tensor<16x16xi32, #src>
  %src_base = tt.splat %x : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #src>
  %src_ptr = tt.addptr %src_base, %src_offset : tensor<16x16x!tt.ptr<f32>, #src>, tensor<16x16xi32, #src>
  %v = tt.load %src_ptr : tensor<16x16x!tt.ptr<f32>, #src>
  %converted = ttg.convert_layout %v : tensor<16x16xf32, #src> -> tensor<16x16xf32, #dst>
  %dst_i = tt.make_range {start=0:i32, end=16:i32} : tensor<16xi32, #ttg.slice<{dim=1,parent=#dst}>>
  %dst_j = tt.make_range {start=0:i32, end=16:i32} : tensor<16xi32, #ttg.slice<{dim=0,parent=#dst}>>
  %dst_i1 = tt.expand_dims %dst_i {axis=1:i32} : tensor<16xi32, #ttg.slice<{dim=1,parent=#dst}>> -> tensor<16x1xi32, #dst>
  %dst_j1 = tt.expand_dims %dst_j {axis=0:i32} : tensor<16xi32, #ttg.slice<{dim=0,parent=#dst}>> -> tensor<1x16xi32, #dst>
  %dst_rows = tt.broadcast %dst_i1 : tensor<16x1xi32, #dst> -> tensor<16x16xi32, #dst>
  %dst_cols = tt.broadcast %dst_j1 : tensor<1x16xi32, #dst> -> tensor<16x16xi32, #dst>
  %dst_stride = arith.constant dense<16> : tensor<16x16xi32, #dst>
  %dst_scaled = arith.muli %dst_rows, %dst_stride : tensor<16x16xi32, #dst>
  %dst_offset = arith.addi %dst_scaled, %dst_cols : tensor<16x16xi32, #dst>
  %dst_base = tt.splat %y : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #dst>
  %dst_ptr = tt.addptr %dst_base, %dst_offset : tensor<16x16x!tt.ptr<f32>, #dst>, tensor<16x16xi32, #dst>
  tt.store %dst_ptr, %converted : tensor<16x16x!tt.ptr<f32>, #dst>
  tt.return
 }
}
