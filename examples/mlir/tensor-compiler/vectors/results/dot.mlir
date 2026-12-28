#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0)[s0] -> (-d0 + s0, 4)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %cst = arith.constant dense<0> : vector<4xi32>
    %cst_0 = arith.constant dense<0> : vector<3xi32>
    %cst_1 = arith.constant dense<0> : vector<2x3xi32>
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_2 : index
    cf.assert %0, "M mismatch"
    %dim_3 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %1, "K mismatch"
    %dim_5 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_6 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_5, %dim_6 : index
    cf.assert %2, "N mismatch"
    %dim_7 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_5, %dim_7 : index
    cf.assert %3, "N mismatch"
    %4 = scf.for %arg4 = %c0 to %dim step %c2 iter_args(%arg5 = %arg2) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = scf.for %arg8 = %c0 to %dim_3 step %c4 iter_args(%arg9 = %arg7) -> (tensor<?x?xi32>) {
          %8 = affine.min #map(%arg4)[%dim]
          %9 = affine.min #map1(%arg6)[%dim_5]
          %10 = affine.min #map2(%arg8)[%dim_3]
          %extracted_slice = tensor.extract_slice %arg0[%arg4, %arg8] [%8, %10] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_8 = tensor.extract_slice %arg1[%arg8, %arg6] [%10, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_9 = tensor.extract_slice %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %11 = vector.create_mask %8, %10 : vector<2x4xi1>
          %12 = vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32, %11 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.transfer_read %extracted_slice_8[%c0, %c0], %c0_i32, %13 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<4x3xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.transfer_read %extracted_slice_9[%c0, %c0], %c0_i32, %15 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
          %17 = vector.create_mask %8, %9, %10 : vector<2x3x4xi1>
          %18 = vector.extract %12[0] : vector<4xi32> from vector<2x4xi32>
          %19 = vector.extract %14[0, 0] : i32 from vector<4x3xi32>
          %20 = vector.insert %19, %cst [0] : i32 into vector<4xi32>
          %21 = vector.extract %14[1, 0] : i32 from vector<4x3xi32>
          %22 = vector.insert %21, %20 [1] : i32 into vector<4xi32>
          %23 = vector.extract %14[2, 0] : i32 from vector<4x3xi32>
          %24 = vector.insert %23, %22 [2] : i32 into vector<4xi32>
          %25 = vector.extract %14[3, 0] : i32 from vector<4x3xi32>
          %26 = vector.insert %25, %24 [3] : i32 into vector<4xi32>
          %27 = vector.extract %16[0, 0] : i32 from vector<2x3xi32>
          %28 = vector.extract %17[0, 0] : vector<4xi1> from vector<2x3x4xi1>
          %29 = arith.muli %18, %26 : vector<4xi32>
          %30 = vector.mask %28 { vector.reduction <add>, %29, %27 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %31 = vector.insert %30, %cst_0 [0] : i32 into vector<3xi32>
          %32 = vector.extract %14[0, 1] : i32 from vector<4x3xi32>
          %33 = vector.insert %32, %cst [0] : i32 into vector<4xi32>
          %34 = vector.extract %14[1, 1] : i32 from vector<4x3xi32>
          %35 = vector.insert %34, %33 [1] : i32 into vector<4xi32>
          %36 = vector.extract %14[2, 1] : i32 from vector<4x3xi32>
          %37 = vector.insert %36, %35 [2] : i32 into vector<4xi32>
          %38 = vector.extract %14[3, 1] : i32 from vector<4x3xi32>
          %39 = vector.insert %38, %37 [3] : i32 into vector<4xi32>
          %40 = vector.extract %16[0, 1] : i32 from vector<2x3xi32>
          %41 = vector.extract %17[0, 1] : vector<4xi1> from vector<2x3x4xi1>
          %42 = arith.muli %18, %39 : vector<4xi32>
          %43 = vector.mask %41 { vector.reduction <add>, %42, %40 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %44 = vector.insert %43, %31 [1] : i32 into vector<3xi32>
          %45 = vector.extract %14[0, 2] : i32 from vector<4x3xi32>
          %46 = vector.insert %45, %cst [0] : i32 into vector<4xi32>
          %47 = vector.extract %14[1, 2] : i32 from vector<4x3xi32>
          %48 = vector.insert %47, %46 [1] : i32 into vector<4xi32>
          %49 = vector.extract %14[2, 2] : i32 from vector<4x3xi32>
          %50 = vector.insert %49, %48 [2] : i32 into vector<4xi32>
          %51 = vector.extract %14[3, 2] : i32 from vector<4x3xi32>
          %52 = vector.insert %51, %50 [3] : i32 into vector<4xi32>
          %53 = vector.extract %16[0, 2] : i32 from vector<2x3xi32>
          %54 = vector.extract %17[0, 2] : vector<4xi1> from vector<2x3x4xi1>
          %55 = arith.muli %18, %52 : vector<4xi32>
          %56 = vector.mask %54 { vector.reduction <add>, %55, %53 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %57 = vector.insert %56, %44 [2] : i32 into vector<3xi32>
          %58 = vector.insert %57, %cst_1 [0] : vector<3xi32> into vector<2x3xi32>
          %59 = vector.extract %12[1] : vector<4xi32> from vector<2x4xi32>
          %60 = vector.extract %16[1, 0] : i32 from vector<2x3xi32>
          %61 = vector.extract %17[1, 0] : vector<4xi1> from vector<2x3x4xi1>
          %62 = arith.muli %59, %26 : vector<4xi32>
          %63 = vector.mask %61 { vector.reduction <add>, %62, %60 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %64 = vector.insert %63, %cst_0 [0] : i32 into vector<3xi32>
          %65 = vector.extract %16[1, 1] : i32 from vector<2x3xi32>
          %66 = vector.extract %17[1, 1] : vector<4xi1> from vector<2x3x4xi1>
          %67 = arith.muli %59, %39 : vector<4xi32>
          %68 = vector.mask %66 { vector.reduction <add>, %67, %65 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %69 = vector.insert %68, %64 [1] : i32 into vector<3xi32>
          %70 = vector.extract %16[1, 2] : i32 from vector<2x3xi32>
          %71 = vector.extract %17[1, 2] : vector<4xi1> from vector<2x3x4xi1>
          %72 = arith.muli %59, %52 : vector<4xi32>
          %73 = vector.mask %71 { vector.reduction <add>, %72, %70 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %74 = vector.insert %73, %69 [2] : i32 into vector<3xi32>
          %75 = vector.insert %74, %58 [1] : vector<3xi32> into vector<2x3xi32>
          %76 = vector.transfer_write %75, %extracted_slice_9[%c0, %c0], %15 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %76 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
          scf.yield %inserted_slice : tensor<?x?xi32>
        }
        scf.yield %7 : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    %5 = scf.for %arg4 = %c0 to %dim_2 step %c2 iter_args(%arg5 = %4) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_7 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = affine.min #map(%arg4)[%dim_2]
        %8 = affine.min #map1(%arg6)[%dim_7]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%8] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_8 = tensor.extract_slice %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %9 = vector.create_mask %8 : vector<3xi1>
        %10 = vector.transfer_read %extracted_slice[%c0], %c0_i32, %9 {in_bounds = [true]} : tensor<?xi32>, vector<3xi32>
        %11 = vector.broadcast %10 : vector<3xi32> to vector<2x3xi32>
        %12 = vector.create_mask %7, %8 : vector<2x3xi1>
        %13 = vector.transfer_read %extracted_slice_8[%c0, %c0], %c0_i32, %12 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
        %14 = arith.addi %13, %11 : vector<2x3xi32>
        %15 = vector.transfer_write %14, %extracted_slice_8[%c0, %c0], %12 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %15 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %4, %5 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %cst = arith.constant dense<0> : vector<4xi32>
    %cst_0 = arith.constant dense<0> : vector<3xi32>
    %cst_1 = arith.constant dense<0> : vector<2x3xi32>
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
    %dim_2 = tensor.dim %arg2, %c0 : tensor<?x?xi32>
    %0 = arith.cmpi eq, %dim, %dim_2 : index
    cf.assert %0, "M mismatch"
    %dim_3 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
    %dim_4 = tensor.dim %arg1, %c0 : tensor<?x?xi32>
    %1 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %1, "K mismatch"
    %dim_5 = tensor.dim %arg1, %c1 : tensor<?x?xi32>
    %dim_6 = tensor.dim %arg2, %c1 : tensor<?x?xi32>
    %2 = arith.cmpi eq, %dim_5, %dim_6 : index
    cf.assert %2, "N mismatch"
    %dim_7 = tensor.dim %arg3, %c0 : tensor<?xi32>
    %3 = arith.cmpi eq, %dim_5, %dim_7 : index
    cf.assert %3, "N mismatch"
    %4 = scf.for %arg4 = %c0 to %dim step %c2 iter_args(%arg5 = %arg2) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_5 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = scf.for %arg8 = %c0 to %dim_3 step %c4 iter_args(%arg9 = %arg7) -> (tensor<?x?xi32>) {
          %8 = affine.min #map(%arg4)[%dim]
          %9 = affine.min #map1(%arg6)[%dim_5]
          %10 = affine.min #map2(%arg8)[%dim_3]
          %extracted_slice = tensor.extract_slice %arg0[%arg4, %arg8] [%8, %10] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_8 = tensor.extract_slice %arg1[%arg8, %arg6] [%10, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %extracted_slice_9 = tensor.extract_slice %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
          %11 = vector.create_mask %8, %10 : vector<2x4xi1>
          %12 = vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32, %11 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.transfer_read %extracted_slice_8[%c0, %c0], %c0_i32, %13 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<4x3xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.transfer_read %extracted_slice_9[%c0, %c0], %c0_i32, %15 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
          %17 = vector.create_mask %8, %9, %10 : vector<2x3x4xi1>
          %18 = vector.extract %12[0] : vector<4xi32> from vector<2x4xi32>
          %19 = vector.extract %14[0, 0] : i32 from vector<4x3xi32>
          %20 = vector.insert %19, %cst [0] : i32 into vector<4xi32>
          %21 = vector.extract %14[1, 0] : i32 from vector<4x3xi32>
          %22 = vector.insert %21, %20 [1] : i32 into vector<4xi32>
          %23 = vector.extract %14[2, 0] : i32 from vector<4x3xi32>
          %24 = vector.insert %23, %22 [2] : i32 into vector<4xi32>
          %25 = vector.extract %14[3, 0] : i32 from vector<4x3xi32>
          %26 = vector.insert %25, %24 [3] : i32 into vector<4xi32>
          %27 = vector.extract %16[0, 0] : i32 from vector<2x3xi32>
          %28 = vector.extract %17[0, 0] : vector<4xi1> from vector<2x3x4xi1>
          %29 = arith.muli %18, %26 : vector<4xi32>
          %30 = vector.mask %28 { vector.reduction <add>, %29, %27 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %31 = vector.insert %30, %cst_0 [0] : i32 into vector<3xi32>
          %32 = vector.extract %14[0, 1] : i32 from vector<4x3xi32>
          %33 = vector.insert %32, %cst [0] : i32 into vector<4xi32>
          %34 = vector.extract %14[1, 1] : i32 from vector<4x3xi32>
          %35 = vector.insert %34, %33 [1] : i32 into vector<4xi32>
          %36 = vector.extract %14[2, 1] : i32 from vector<4x3xi32>
          %37 = vector.insert %36, %35 [2] : i32 into vector<4xi32>
          %38 = vector.extract %14[3, 1] : i32 from vector<4x3xi32>
          %39 = vector.insert %38, %37 [3] : i32 into vector<4xi32>
          %40 = vector.extract %16[0, 1] : i32 from vector<2x3xi32>
          %41 = vector.extract %17[0, 1] : vector<4xi1> from vector<2x3x4xi1>
          %42 = arith.muli %18, %39 : vector<4xi32>
          %43 = vector.mask %41 { vector.reduction <add>, %42, %40 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %44 = vector.insert %43, %31 [1] : i32 into vector<3xi32>
          %45 = vector.extract %14[0, 2] : i32 from vector<4x3xi32>
          %46 = vector.insert %45, %cst [0] : i32 into vector<4xi32>
          %47 = vector.extract %14[1, 2] : i32 from vector<4x3xi32>
          %48 = vector.insert %47, %46 [1] : i32 into vector<4xi32>
          %49 = vector.extract %14[2, 2] : i32 from vector<4x3xi32>
          %50 = vector.insert %49, %48 [2] : i32 into vector<4xi32>
          %51 = vector.extract %14[3, 2] : i32 from vector<4x3xi32>
          %52 = vector.insert %51, %50 [3] : i32 into vector<4xi32>
          %53 = vector.extract %16[0, 2] : i32 from vector<2x3xi32>
          %54 = vector.extract %17[0, 2] : vector<4xi1> from vector<2x3x4xi1>
          %55 = arith.muli %18, %52 : vector<4xi32>
          %56 = vector.mask %54 { vector.reduction <add>, %55, %53 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %57 = vector.insert %56, %44 [2] : i32 into vector<3xi32>
          %58 = vector.insert %57, %cst_1 [0] : vector<3xi32> into vector<2x3xi32>
          %59 = vector.extract %12[1] : vector<4xi32> from vector<2x4xi32>
          %60 = vector.extract %16[1, 0] : i32 from vector<2x3xi32>
          %61 = vector.extract %17[1, 0] : vector<4xi1> from vector<2x3x4xi1>
          %62 = arith.muli %59, %26 : vector<4xi32>
          %63 = vector.mask %61 { vector.reduction <add>, %62, %60 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %64 = vector.insert %63, %cst_0 [0] : i32 into vector<3xi32>
          %65 = vector.extract %16[1, 1] : i32 from vector<2x3xi32>
          %66 = vector.extract %17[1, 1] : vector<4xi1> from vector<2x3x4xi1>
          %67 = arith.muli %59, %39 : vector<4xi32>
          %68 = vector.mask %66 { vector.reduction <add>, %67, %65 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %69 = vector.insert %68, %64 [1] : i32 into vector<3xi32>
          %70 = vector.extract %16[1, 2] : i32 from vector<2x3xi32>
          %71 = vector.extract %17[1, 2] : vector<4xi1> from vector<2x3x4xi1>
          %72 = arith.muli %59, %52 : vector<4xi32>
          %73 = vector.mask %71 { vector.reduction <add>, %72, %70 : vector<4xi32> into i32 } : vector<4xi1> -> i32
          %74 = vector.insert %73, %69 [2] : i32 into vector<3xi32>
          %75 = vector.insert %74, %58 [1] : vector<3xi32> into vector<2x3xi32>
          %76 = vector.transfer_write %75, %extracted_slice_9[%c0, %c0], %15 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %76 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
          scf.yield %inserted_slice : tensor<?x?xi32>
        }
        scf.yield %7 : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    %5 = scf.for %arg4 = %c0 to %dim_2 step %c2 iter_args(%arg5 = %4) -> (tensor<?x?xi32>) {
      %6 = scf.for %arg6 = %c0 to %dim_7 step %c3 iter_args(%arg7 = %arg5) -> (tensor<?x?xi32>) {
        %7 = affine.min #map(%arg4)[%dim_2]
        %8 = affine.min #map1(%arg6)[%dim_7]
        %extracted_slice = tensor.extract_slice %arg3[%arg6] [%8] [1] : tensor<?xi32> to tensor<?xi32>
        %extracted_slice_8 = tensor.extract_slice %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> to tensor<?x?xi32>
        %9 = vector.create_mask %8 : vector<3xi1>
        %10 = vector.transfer_read %extracted_slice[%c0], %c0_i32, %9 {in_bounds = [true]} : tensor<?xi32>, vector<3xi32>
        %11 = vector.broadcast %10 : vector<3xi32> to vector<2x3xi32>
        %12 = vector.create_mask %7, %8 : vector<2x3xi1>
        %13 = vector.transfer_read %extracted_slice_8[%c0, %c0], %c0_i32, %12 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
        %14 = arith.addi %13, %11 : vector<2x3xi32>
        %15 = vector.transfer_write %14, %extracted_slice_8[%c0, %c0], %12 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %15 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %5 : tensor<?x?xi32>
  }
}
