#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0)[s0] -> (-d0 + s0, 4)>
#map3 = affine_map<(d0, d1) -> (d0, 0, d1)>
#map4 = affine_map<(d0, d1) -> (0, d1, d0)>
#map5 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map6 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map7 = affine_map<(d0) -> (0, d0)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_0 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %4 = scf.for %arg4 = %c0 to %dim step %c2 iter_args(%arg5 = %arg2) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_3 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = scf.for %arg8 = %c0 to %dim_1 step %c4 iter_args(%arg9 = %arg7) -> (tensor<?x?xi32>) {
          %8 = affine.min #map(%arg4)[%dim]
          %9 = affine.min #map1(%arg6)[%dim_3]
          %10 = affine.min #map2(%arg8)[%dim_1]
          %extracted_slice = tensor.extract_slice %arg0[%arg4, %arg8] [%8, %10] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_6 = tensor.extract_slice %arg1[%arg8, %arg6] [%10, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_7 = tensor.extract_slice %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %11 = vector.create_mask %8, %10 : vector<2x4xi1>
          %12 = vector.mask %11 { vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32 {in_bounds = [true, true, true], permutation_map = #map3} : tensor<?x?xi32>, vector<2x3x4xi32> } : vector<2x4xi1> -> vector<2x3x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.mask %13 { vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32 {in_bounds = [true, true, true], permutation_map = #map4} : tensor<?x?xi32>, vector<2x3x4xi32> } : vector<4x3xi1> -> vector<2x3x4xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.mask %15 { vector.transfer_read %extracted_slice_7[%c0, %c0], %c0_i32 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32> } : vector<2x3xi1> -> vector<2x3xi32>
          %17 = vector.create_mask %8, %9, %10 : vector<2x3x4xi1>
          %18 = vector.mask %17 { vector.contract {indexing_maps = [#map5, #map5, #map6], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %12, %14, %16 : vector<2x3x4xi32>, vector<2x3x4xi32> into vector<2x3xi32> } : vector<2x3x4xi1> -> vector<2x3xi32>
          %19 = vector.mask %15 { vector.transfer_write %18, %extracted_slice_7[%c0, %c0] {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32> } : vector<2x3xi1> -> tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %19 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
          scf.yield %inserted_slice : tensor<?x?xi32>
        }
        scf.yield %7 : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    %5 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %4) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = affine.min #map(%arg4)[%dim_0]
        %8 = affine.min #map1(%arg6)[%dim_5]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%8] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_6 = tensor.extract_slice %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %9 = vector.create_mask %8 : vector<3xi1>
        %10 = vector.mask %9 { vector.transfer_read %extracted_slice[%c0], %c0_i32 {in_bounds = [true, true], permutation_map = #map7} : tensor<?xi32>, vector<2x3xi32> } : vector<3xi1> -> vector<2x3xi32>
        %11 = vector.create_mask %7, %8 : vector<2x3xi1>
        %12 = vector.mask %11 { vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32> } : vector<2x3xi1> -> vector<2x3xi32>
        %13 = arith.addi %12, %10 : vector<2x3xi32>
        %14 = vector.mask %11 { vector.transfer_write %13, %extracted_slice_6[%c0, %c0] {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32> } : vector<2x3xi1> -> tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %14 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %4, %5 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_0 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_0 : index
    cf.assert %0, "M mismatch"
    %dim_1 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_1, %dim_2 : index
    cf.assert %1, "K mismatch"
    %dim_3 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %2, "N mismatch"
    %dim_5 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_3, %dim_5 : index
    cf.assert %3, "N mismatch"
    %4 = scf.for %arg4 = %c0 to %dim step %c2 iter_args(%arg5 = %arg2) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_3 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = scf.for %arg8 = %c0 to %dim_1 step %c4 iter_args(%arg9 = %arg7) -> (tensor<?x?xi32>) {
          %8 = affine.min #map(%arg4)[%dim]
          %9 = affine.min #map1(%arg6)[%dim_3]
          %10 = affine.min #map2(%arg8)[%dim_1]
          %extracted_slice = tensor.extract_slice %arg0[%arg4, %arg8] [%8, %10] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_6 = tensor.extract_slice %arg1[%arg8, %arg6] [%10, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_7 = tensor.extract_slice %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %11 = vector.create_mask %8, %10 : vector<2x4xi1>
          %12 = vector.mask %11 { vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32 {in_bounds = [true, true, true], permutation_map = #map3} : tensor<?x?xi32>, vector<2x3x4xi32> } : vector<2x4xi1> -> vector<2x3x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.mask %13 { vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32 {in_bounds = [true, true, true], permutation_map = #map4} : tensor<?x?xi32>, vector<2x3x4xi32> } : vector<4x3xi1> -> vector<2x3x4xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.mask %15 { vector.transfer_read %extracted_slice_7[%c0, %c0], %c0_i32 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32> } : vector<2x3xi1> -> vector<2x3xi32>
          %17 = vector.create_mask %8, %9, %10 : vector<2x3x4xi1>
          %18 = vector.mask %17 { vector.contract {indexing_maps = [#map5, #map5, #map6], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %12, %14, %16 : vector<2x3x4xi32>, vector<2x3x4xi32> into vector<2x3xi32> } : vector<2x3x4xi1> -> vector<2x3xi32>
          %19 = vector.mask %15 { vector.transfer_write %18, %extracted_slice_7[%c0, %c0] {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32> } : vector<2x3xi1> -> tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %19 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
          scf.yield %inserted_slice : tensor<?x?xi32>
        }
        scf.yield %7 : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    %5 = scf.for %arg4 = %c0 to %dim_0 step %c2 iter_args(%arg5 = %4) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = affine.min #map(%arg4)[%dim_0]
        %8 = affine.min #map1(%arg6)[%dim_5]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%8] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_6 = tensor.extract_slice %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %9 = vector.create_mask %8 : vector<3xi1>
        %10 = vector.mask %9 { vector.transfer_read %extracted_slice[%c0], %c0_i32 {in_bounds = [true, true], permutation_map = #map7} : tensor<?xi32>, vector<2x3xi32> } : vector<3xi1> -> vector<2x3xi32>
        %11 = vector.create_mask %7, %8 : vector<2x3xi1>
        %12 = vector.mask %11 { vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32> } : vector<2x3xi1> -> vector<2x3xi32>
        %13 = arith.addi %12, %10 : vector<2x3xi32>
        %14 = vector.mask %11 { vector.transfer_write %13, %extracted_slice_6[%c0, %c0] {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32> } : vector<2x3xi1> -> tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %14 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %5 : tensor<?x?xi32>
  }
}
