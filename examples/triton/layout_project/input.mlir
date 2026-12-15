// Each program transposes one independent 32x32 tile: Y[i,j] = X[i + 32*j] when j < valid_cols, else 0.
// Allocations hold grid_size*1024 f32 elements; base pointers are 16-byte aligned.
#initial = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #initial}>
#col = #ttg.slice<{dim = 0, parent = #initial}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:89"} {
  tt.func public @copy_tile(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %valid_cols: i32) {
    %pid = tt.get_program_id x : i32
    %tile_size = arith.constant 1024 : i32
    %tile_offset = arith.muli %pid, %tile_size : i32
    %src_tile = tt.addptr %src, %tile_offset : !tt.ptr<f32>, i32
    %dst_tile = tt.addptr %dst, %tile_offset : !tt.ptr<f32>, i32
    %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #row>
    %j = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32, #col>
    %i1 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32, #row> -> tensor<32x1xi32, #initial>
    %j1 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32, #col> -> tensor<1x32xi32, #initial>
    %rows = tt.broadcast %i1 : tensor<32x1xi32, #initial> -> tensor<32x32xi32, #initial>
    %cols = tt.broadcast %j1 : tensor<1x32xi32, #initial> -> tensor<32x32xi32, #initial>
    %stride = arith.constant dense<32> : tensor<32x32xi32, #initial>
    %read_col = arith.muli %cols, %stride : tensor<32x32xi32, #initial>
    %read_offset = arith.addi %rows, %read_col : tensor<32x32xi32, #initial>
    %write_row = arith.muli %rows, %stride : tensor<32x32xi32, #initial>
    %write_offset = arith.addi %write_row, %cols : tensor<32x32xi32, #initial>
    %srcs = tt.splat %src_tile : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #initial>
    %dsts = tt.splat %dst_tile : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, #initial>
    %p = tt.addptr %srcs, %read_offset : tensor<32x32x!tt.ptr<f32>, #initial>, tensor<32x32xi32, #initial>
    %q = tt.addptr %dsts, %write_offset : tensor<32x32x!tt.ptr<f32>, #initial>, tensor<32x32xi32, #initial>
    %limit = tt.splat %valid_cols : i32 -> tensor<32x32xi32, #initial>
    %mask = arith.cmpi slt, %cols, %limit : tensor<32x32xi32, #initial>
    %zero = arith.constant dense<0.0> : tensor<32x32xf32, #initial>
    %value = tt.load %p, %mask, %zero : tensor<32x32x!tt.ptr<f32>, #initial>
    tt.store %q, %value : tensor<32x32x!tt.ptr<f32>, #initial>
    tt.return
  }
}
