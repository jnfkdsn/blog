// A[r,c] = 10*r + c. The caller provides nonoverlapping, dense arrays.
func.func @window(%a: memref<3x5xi32>, %tile: memref<2x3xi32>,
                  %row: memref<3xi32>, %turn: memref<3x2xi32>,
                  %patch: memref<3x5xi32>) attributes {llvm.emit_c_interface} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c3 = arith.constant 3 : index
  %pad = arith.constant -1 : i32
  %v = vector.transfer_read %a[%c2, %c3], %pad : memref<3x5xi32>, vector<2x3xi32>
  vector.transfer_write %v, %tile[%c0, %c0] {in_bounds = [true, true]}
      : vector<2x3xi32>, memref<2x3xi32>
  %line = vector.transfer_read %a[%c2, %c3], %pad
      {permutation_map = affine_map<(i,j) -> (j)>} : memref<3x5xi32>, vector<3xi32>
  vector.transfer_write %line, %row[%c0] {in_bounds = [true]} : vector<3xi32>, memref<3xi32>
  %gate = vector.create_mask %c1, %c2 : vector<2x3xi1>
  %t = vector.transfer_read %a[%c1, %c1], %pad, %gate
      {permutation_map = affine_map<(i,j) -> (j,i)>, in_bounds = [true, true]}
      : memref<3x5xi32>, vector<3x2xi32>
  vector.transfer_write %t, %turn[%c0, %c0] {in_bounds = [true, true]}
      : vector<3x2xi32>, memref<3x2xi32>
  %inc = arith.constant dense<1> : vector<2x3xi32>
  %y = arith.addi %v, %inc : vector<2x3xi32>
  vector.transfer_write %y, %patch[%c2, %c3] : vector<2x3xi32>, memref<3x5xi32>
  return
}
