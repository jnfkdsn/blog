module {
  func.func @window(%arg0: memref<3x5xi32>, %arg1: memref<2x3xi32>, %arg2: memref<3xi32>, %arg3: memref<3x2xi32>, %arg4: memref<3x5xi32>) attributes {llvm.emit_c_interface} {
    %cst = arith.constant dense<1> : vector<2x3xi32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c-1_i32 = arith.constant -1 : i32
    %0 = vector.transfer_read %arg0[%c2, %c3], %c-1_i32 : memref<3x5xi32>, vector<2x3xi32>
    vector.transfer_write %0, %arg1[%c0, %c0] {in_bounds = [true, true]} : vector<2x3xi32>, memref<2x3xi32>
    %1 = vector.transfer_read %arg0[%c2, %c3], %c-1_i32 : memref<3x5xi32>, vector<3xi32>
    vector.transfer_write %1, %arg2[%c0] {in_bounds = [true]} : vector<3xi32>, memref<3xi32>
    %2 = vector.constant_mask [1, 2] : vector<2x3xi1>
    %3 = vector.transfer_read %arg0[%c1, %c1], %c-1_i32, %2 {in_bounds = [true, true]} : memref<3x5xi32>, vector<2x3xi32>
    %4 = vector.transpose %3, [1, 0] : vector<2x3xi32> to vector<3x2xi32>
    vector.transfer_write %4, %arg3[%c0, %c0] {in_bounds = [true, true]} : vector<3x2xi32>, memref<3x2xi32>
    %5 = arith.addi %0, %cst : vector<2x3xi32>
    vector.transfer_write %5, %arg4[%c2, %c3] : vector<2x3xi32>, memref<3x5xi32>
    return
  }
}
