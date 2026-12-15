// A single 32x32 row-major copy: Y[i,j] = X[32*i+j] when j < valid_cols, else 0.
// Both allocations hold 1024 f32 elements and their base pointers are 16-byte aligned.
module {
  tt.func public @copy_tile(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %valid_cols: i32) {
    %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %j = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %i1 = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %j1 = tt.expand_dims %j {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %rows = tt.broadcast %i1 : tensor<32x1xi32> -> tensor<32x32xi32>
    %cols = tt.broadcast %j1 : tensor<1x32xi32> -> tensor<32x32xi32>
    %stride = arith.constant dense<32> : tensor<32x32xi32>
    %read_col = arith.muli %rows, %stride : tensor<32x32xi32>
    %read_offset = arith.addi %cols, %read_col : tensor<32x32xi32>
    %write_row = arith.muli %rows, %stride : tensor<32x32xi32>
    %write_offset = arith.addi %write_row, %cols : tensor<32x32xi32>
    %srcs = tt.splat %src : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
    %p = tt.addptr %srcs, %read_offset : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %q = tt.addptr %dsts, %write_offset : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
    %limit = tt.splat %valid_cols : i32 -> tensor<32x32xi32>
    %mask = arith.cmpi slt, %cols, %limit : tensor<32x32xi32>
    %zero = arith.constant dense<0.0> : tensor<32x32xf32>
    %value = tt.load %p, %mask, %zero : tensor<32x32x!tt.ptr<f32>>
    tt.store %q, %value : tensor<32x32x!tt.ptr<f32>>
    tt.return
  }
}
