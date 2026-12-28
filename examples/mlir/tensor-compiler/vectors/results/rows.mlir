#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0)[s0] -> (-d0 + s0, 4)>
module {
  func.func @both(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi32>) {
    %cst = arith.constant dense<0> : vector<2x3xi32>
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
          %12 = vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32, %11 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32, %13 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<4x3xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.transfer_read %extracted_slice_7[%c0, %c0], %c0_i32, %15 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
          %17 = vector.create_mask %10, %8, %9 : vector<4x2x3xi1>
          %18 = vector.extract %14[0] : vector<3xi32> from vector<4x3xi32>
          %19 = vector.extract %12[0, 0] : i32 from vector<2x4xi32>
          %20 = vector.broadcast %19 : i32 to vector<3xi32>
          %21 = vector.extract %16[0] : vector<3xi32> from vector<2x3xi32>
          %22 = vector.extract %17[0, 0] : vector<3xi1> from vector<4x2x3xi1>
          %23 = arith.muli %20, %18 : vector<3xi32>
          %24 = arith.addi %23, %21 : vector<3xi32>
          %25 = arith.select %22, %24, %21 : vector<3xi1>, vector<3xi32>
          %26 = vector.extract %12[1, 0] : i32 from vector<2x4xi32>
          %27 = vector.broadcast %26 : i32 to vector<3xi32>
          %28 = vector.extract %16[1] : vector<3xi32> from vector<2x3xi32>
          %29 = vector.extract %17[0, 1] : vector<3xi1> from vector<4x2x3xi1>
          %30 = arith.muli %27, %18 : vector<3xi32>
          %31 = arith.addi %30, %28 : vector<3xi32>
          %32 = arith.select %29, %31, %28 : vector<3xi1>, vector<3xi32>
          %33 = vector.extract %14[1] : vector<3xi32> from vector<4x3xi32>
          %34 = vector.extract %12[0, 1] : i32 from vector<2x4xi32>
          %35 = vector.broadcast %34 : i32 to vector<3xi32>
          %36 = vector.extract %17[1, 0] : vector<3xi1> from vector<4x2x3xi1>
          %37 = arith.muli %35, %33 : vector<3xi32>
          %38 = arith.addi %37, %25 : vector<3xi32>
          %39 = arith.select %36, %38, %25 : vector<3xi1>, vector<3xi32>
          %40 = vector.extract %12[1, 1] : i32 from vector<2x4xi32>
          %41 = vector.broadcast %40 : i32 to vector<3xi32>
          %42 = vector.extract %17[1, 1] : vector<3xi1> from vector<4x2x3xi1>
          %43 = arith.muli %41, %33 : vector<3xi32>
          %44 = arith.addi %43, %32 : vector<3xi32>
          %45 = arith.select %42, %44, %32 : vector<3xi1>, vector<3xi32>
          %46 = vector.extract %14[2] : vector<3xi32> from vector<4x3xi32>
          %47 = vector.extract %12[0, 2] : i32 from vector<2x4xi32>
          %48 = vector.broadcast %47 : i32 to vector<3xi32>
          %49 = vector.extract %17[2, 0] : vector<3xi1> from vector<4x2x3xi1>
          %50 = arith.muli %48, %46 : vector<3xi32>
          %51 = arith.addi %50, %39 : vector<3xi32>
          %52 = arith.select %49, %51, %39 : vector<3xi1>, vector<3xi32>
          %53 = vector.extract %12[1, 2] : i32 from vector<2x4xi32>
          %54 = vector.broadcast %53 : i32 to vector<3xi32>
          %55 = vector.extract %17[2, 1] : vector<3xi1> from vector<4x2x3xi1>
          %56 = arith.muli %54, %46 : vector<3xi32>
          %57 = arith.addi %56, %45 : vector<3xi32>
          %58 = arith.select %55, %57, %45 : vector<3xi1>, vector<3xi32>
          %59 = vector.extract %14[3] : vector<3xi32> from vector<4x3xi32>
          %60 = vector.extract %12[0, 3] : i32 from vector<2x4xi32>
          %61 = vector.broadcast %60 : i32 to vector<3xi32>
          %62 = vector.extract %17[3, 0] : vector<3xi1> from vector<4x2x3xi1>
          %63 = arith.muli %61, %59 : vector<3xi32>
          %64 = arith.addi %63, %52 : vector<3xi32>
          %65 = arith.select %62, %64, %52 : vector<3xi1>, vector<3xi32>
          %66 = vector.insert %65, %cst [0] : vector<3xi32> into vector<2x3xi32>
          %67 = vector.extract %12[1, 3] : i32 from vector<2x4xi32>
          %68 = vector.broadcast %67 : i32 to vector<3xi32>
          %69 = vector.extract %17[3, 1] : vector<3xi1> from vector<4x2x3xi1>
          %70 = arith.muli %68, %59 : vector<3xi32>
          %71 = arith.addi %70, %58 : vector<3xi32>
          %72 = arith.select %69, %71, %58 : vector<3xi1>, vector<3xi32>
          %73 = vector.insert %72, %66 [1] : vector<3xi32> into vector<2x3xi32>
          %74 = vector.transfer_write %73, %extracted_slice_7[%c0, %c0], %15 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %74 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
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
        %10 = vector.transfer_read %extracted_slice[%c0], %c0_i32, %9 {in_bounds = [true]} : tensor<?xi32>, vector<3xi32>
        %11 = vector.broadcast %10 : vector<3xi32> to vector<2x3xi32>
        %12 = vector.create_mask %7, %8 : vector<2x3xi1>
        %13 = vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32, %12 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
        %14 = arith.addi %13, %11 : vector<2x3xi32>
        %15 = vector.transfer_write %14, %extracted_slice_6[%c0, %c0], %12 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %15 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %4, %5 : tensor<?x?xi32>, tensor<?x?xi32>
  }
  func.func @last(%arg0: tensor<?x?xi32>, %arg1: tensor<?x?xi32>, %arg2: tensor<?x?xi32> {bufferization.writable = false}, %arg3: tensor<?xi32>) -> tensor<?x?xi32> {
    %cst = arith.constant dense<0> : vector<2x3xi32>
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
          %12 = vector.transfer_read %extracted_slice[%c0, %c0], %c0_i32, %11 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x4xi32>
          %13 = vector.create_mask %10, %9 : vector<4x3xi1>
          %14 = vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32, %13 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<4x3xi32>
          %15 = vector.create_mask %8, %9 : vector<2x3xi1>
          %16 = vector.transfer_read %extracted_slice_7[%c0, %c0], %c0_i32, %15 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
          %17 = vector.create_mask %10, %8, %9 : vector<4x2x3xi1>
          %18 = vector.extract %14[0] : vector<3xi32> from vector<4x3xi32>
          %19 = vector.extract %12[0, 0] : i32 from vector<2x4xi32>
          %20 = vector.broadcast %19 : i32 to vector<3xi32>
          %21 = vector.extract %16[0] : vector<3xi32> from vector<2x3xi32>
          %22 = vector.extract %17[0, 0] : vector<3xi1> from vector<4x2x3xi1>
          %23 = arith.muli %20, %18 : vector<3xi32>
          %24 = arith.addi %23, %21 : vector<3xi32>
          %25 = arith.select %22, %24, %21 : vector<3xi1>, vector<3xi32>
          %26 = vector.extract %12[1, 0] : i32 from vector<2x4xi32>
          %27 = vector.broadcast %26 : i32 to vector<3xi32>
          %28 = vector.extract %16[1] : vector<3xi32> from vector<2x3xi32>
          %29 = vector.extract %17[0, 1] : vector<3xi1> from vector<4x2x3xi1>
          %30 = arith.muli %27, %18 : vector<3xi32>
          %31 = arith.addi %30, %28 : vector<3xi32>
          %32 = arith.select %29, %31, %28 : vector<3xi1>, vector<3xi32>
          %33 = vector.extract %14[1] : vector<3xi32> from vector<4x3xi32>
          %34 = vector.extract %12[0, 1] : i32 from vector<2x4xi32>
          %35 = vector.broadcast %34 : i32 to vector<3xi32>
          %36 = vector.extract %17[1, 0] : vector<3xi1> from vector<4x2x3xi1>
          %37 = arith.muli %35, %33 : vector<3xi32>
          %38 = arith.addi %37, %25 : vector<3xi32>
          %39 = arith.select %36, %38, %25 : vector<3xi1>, vector<3xi32>
          %40 = vector.extract %12[1, 1] : i32 from vector<2x4xi32>
          %41 = vector.broadcast %40 : i32 to vector<3xi32>
          %42 = vector.extract %17[1, 1] : vector<3xi1> from vector<4x2x3xi1>
          %43 = arith.muli %41, %33 : vector<3xi32>
          %44 = arith.addi %43, %32 : vector<3xi32>
          %45 = arith.select %42, %44, %32 : vector<3xi1>, vector<3xi32>
          %46 = vector.extract %14[2] : vector<3xi32> from vector<4x3xi32>
          %47 = vector.extract %12[0, 2] : i32 from vector<2x4xi32>
          %48 = vector.broadcast %47 : i32 to vector<3xi32>
          %49 = vector.extract %17[2, 0] : vector<3xi1> from vector<4x2x3xi1>
          %50 = arith.muli %48, %46 : vector<3xi32>
          %51 = arith.addi %50, %39 : vector<3xi32>
          %52 = arith.select %49, %51, %39 : vector<3xi1>, vector<3xi32>
          %53 = vector.extract %12[1, 2] : i32 from vector<2x4xi32>
          %54 = vector.broadcast %53 : i32 to vector<3xi32>
          %55 = vector.extract %17[2, 1] : vector<3xi1> from vector<4x2x3xi1>
          %56 = arith.muli %54, %46 : vector<3xi32>
          %57 = arith.addi %56, %45 : vector<3xi32>
          %58 = arith.select %55, %57, %45 : vector<3xi1>, vector<3xi32>
          %59 = vector.extract %14[3] : vector<3xi32> from vector<4x3xi32>
          %60 = vector.extract %12[0, 3] : i32 from vector<2x4xi32>
          %61 = vector.broadcast %60 : i32 to vector<3xi32>
          %62 = vector.extract %17[3, 0] : vector<3xi1> from vector<4x2x3xi1>
          %63 = arith.muli %61, %59 : vector<3xi32>
          %64 = arith.addi %63, %52 : vector<3xi32>
          %65 = arith.select %62, %64, %52 : vector<3xi1>, vector<3xi32>
          %66 = vector.insert %65, %cst [0] : vector<3xi32> into vector<2x3xi32>
          %67 = vector.extract %12[1, 3] : i32 from vector<2x4xi32>
          %68 = vector.broadcast %67 : i32 to vector<3xi32>
          %69 = vector.extract %17[3, 1] : vector<3xi1> from vector<4x2x3xi1>
          %70 = arith.muli %68, %59 : vector<3xi32>
          %71 = arith.addi %70, %58 : vector<3xi32>
          %72 = arith.select %69, %71, %58 : vector<3xi1>, vector<3xi32>
          %73 = vector.insert %72, %66 [1] : vector<3xi32> into vector<2x3xi32>
          %74 = vector.transfer_write %73, %extracted_slice_7[%c0, %c0], %15 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
          %inserted_slice = tensor.insert_slice %74 into %arg9[%arg4, %arg6] [%8, %9] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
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
        %10 = vector.transfer_read %extracted_slice[%c0], %c0_i32, %9 {in_bounds = [true]} : tensor<?xi32>, vector<3xi32>
        %11 = vector.broadcast %10 : vector<3xi32> to vector<2x3xi32>
        %12 = vector.create_mask %7, %8 : vector<2x3xi1>
        %13 = vector.transfer_read %extracted_slice_6[%c0, %c0], %c0_i32, %12 {in_bounds = [true, true]} : tensor<?x?xi32>, vector<2x3xi32>
        %14 = arith.addi %13, %11 : vector<2x3xi32>
        %15 = vector.transfer_write %14, %extracted_slice_6[%c0, %c0], %12 {in_bounds = [true, true]} : vector<2x3xi32>, tensor<?x?xi32>
        %inserted_slice = tensor.insert_slice %15 into %arg7[%arg4, %arg6] [%7, %8] [1, 1] : tensor<?x?xi32> into tensor<?x?xi32>
        scf.yield %inserted_slice : tensor<?x?xi32>
      }
      scf.yield %6 : tensor<?x?xi32>
    }
    return %5 : tensor<?x?xi32>
  }
}
