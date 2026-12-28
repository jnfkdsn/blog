#map = affine_map<(d0)[s0] -> (-d0 + s0, 2)>
#map1 = affine_map<(d0)[s0] -> (-d0 + s0, 3)>
#map2 = affine_map<(d0)[s0] -> (-d0 + s0, 4)>
#map3 = affine_map<()[s0, s1, s2, s3, s4] -> (s0 + s1 * s2 + s3 * s4)>
#map4 = affine_map<()[s0, s1, s2] -> (s0 * s1 + s2)>
#map5 = affine_map<()[s0, s1, s2] -> (s0 + s1 * s2)>
module {
  func.func @both(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> (memref<?x?xi32>, memref<?x?xi32>) {
    %cst = arith.constant dense<0> : vector<4xi32>
    %cst_0 = arith.constant dense<0> : vector<3xi32>
    %cst_1 = arith.constant dense<0> : vector<2x3xi32>
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_2 = memref.dim %arg2, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_2 : index
    cf.assert %0, "M mismatch"
    %dim_3 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_4 = memref.dim %arg1, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %1, "K mismatch"
    %dim_5 = memref.dim %arg1, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_6 = memref.dim %arg2, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_5, %dim_6 : index
    cf.assert %2, "N mismatch"
    %dim_7 = memref.dim %arg3, %c0 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_5, %dim_7 : index
    cf.assert %3, "N mismatch"
    %alloc = memref.alloc(%dim_2, %dim_6) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim step %c2 {
      scf.for %arg5 = %c0 to %dim_5 step %c3 {
        scf.for %arg6 = %c0 to %dim_3 step %c4 {
          %alloca = memref.alloca() : memref<vector<2x4xi32>>
          %alloca_9 = memref.alloca() : memref<vector<2x4xi1>>
          %alloca_10 = memref.alloca() : memref<vector<4x3xi32>>
          %alloca_11 = memref.alloca() : memref<vector<4x3xi1>>
          %alloca_12 = memref.alloca() : memref<vector<2x3xi32>>
          %alloca_13 = memref.alloca() : memref<vector<2x3xi1>>
          %alloca_14 = memref.alloca() : memref<vector<2x3xi32>>
          %alloca_15 = memref.alloca() : memref<vector<2x3xi1>>
          %4 = affine.min #map(%arg4)[%dim]
          %5 = affine.min #map1(%arg5)[%dim_5]
          %6 = affine.min #map2(%arg6)[%dim_3]
          %base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %arg0 : memref<?x?xi32, strided<[?, ?], offset: ?>> -> memref<i32>, index, index, index, index, index
          %7 = affine.apply #map3()[%offset, %arg4, %strides#0, %arg6, %strides#1]
          %reinterpret_cast = memref.reinterpret_cast %base_buffer to offset: [%7], sizes: [%4, %6], strides: [%strides#0, %strides#1] : memref<i32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
          %base_buffer_16, %offset_17, %sizes_18:2, %strides_19:2 = memref.extract_strided_metadata %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>> -> memref<i32>, index, index, index, index, index
          %8 = affine.apply #map3()[%offset_17, %arg6, %strides_19#0, %arg5, %strides_19#1]
          %reinterpret_cast_20 = memref.reinterpret_cast %base_buffer_16 to offset: [%8], sizes: [%6, %5], strides: [%strides_19#0, %strides_19#1] : memref<i32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
          %9 = affine.apply #map4()[%arg4, %dim_6, %arg5]
          %reinterpret_cast_21 = memref.reinterpret_cast %alloc to offset: [%9], sizes: [%4, %5], strides: [%dim_6, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
          %10 = vector.create_mask %4, %6 : vector<2x4xi1>
          memref.store %10, %alloca_9[] : memref<vector<2x4xi1>>
          %11 = vector.type_cast %alloca : memref<vector<2x4xi32>> to memref<2xvector<4xi32>>
          %12 = vector.type_cast %alloca_9 : memref<vector<2x4xi1>> to memref<2xvector<4xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %12[%arg7] : memref<2xvector<4xi1>>
              %83 = scf.for %arg8 = %c0 to %c4 step %c1 iter_args(%arg9 = %cst) -> (vector<4xi32>) {
                %84 = vector.extractelement %82[%arg8 : index] : vector<4xi1>
                %85 = scf.if %84 -> (vector<4xi32>) {
                  %86 = memref.load %reinterpret_cast[%arg7, %arg8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
                  %87 = vector.insertelement %86, %arg9[%arg8 : index] : vector<4xi32>
                  scf.yield %87 : vector<4xi32>
                } else {
                  scf.yield %arg9 : vector<4xi32>
                }
                scf.yield %85 : vector<4xi32>
              }
              memref.store %83, %11[%arg7] : memref<2xvector<4xi32>>
            } else {
              memref.store %cst, %11[%arg7] : memref<2xvector<4xi32>>
            }
          }
          %13 = memref.load %alloca[] : memref<vector<2x4xi32>>
          %14 = vector.create_mask %6, %5 : vector<4x3xi1>
          memref.store %14, %alloca_11[] : memref<vector<4x3xi1>>
          %15 = vector.type_cast %alloca_10 : memref<vector<4x3xi32>> to memref<4xvector<3xi32>>
          %16 = vector.type_cast %alloca_11 : memref<vector<4x3xi1>> to memref<4xvector<3xi1>>
          scf.for %arg7 = %c0 to %c4 step %c1 {
            %81 = arith.cmpi sgt, %6, %arg7 : index
            scf.if %81 {
              %82 = memref.load %16[%arg7] : memref<4xvector<3xi1>>
              %83 = scf.for %arg8 = %c0 to %c3 step %c1 iter_args(%arg9 = %cst_0) -> (vector<3xi32>) {
                %84 = vector.extractelement %82[%arg8 : index] : vector<3xi1>
                %85 = scf.if %84 -> (vector<3xi32>) {
                  %86 = memref.load %reinterpret_cast_20[%arg7, %arg8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
                  %87 = vector.insertelement %86, %arg9[%arg8 : index] : vector<3xi32>
                  scf.yield %87 : vector<3xi32>
                } else {
                  scf.yield %arg9 : vector<3xi32>
                }
                scf.yield %85 : vector<3xi32>
              }
              memref.store %83, %15[%arg7] : memref<4xvector<3xi32>>
            } else {
              memref.store %cst_0, %15[%arg7] : memref<4xvector<3xi32>>
            }
          }
          %17 = memref.load %alloca_10[] : memref<vector<4x3xi32>>
          %18 = vector.create_mask %4, %5 : vector<2x3xi1>
          memref.store %18, %alloca_13[] : memref<vector<2x3xi1>>
          %19 = vector.type_cast %alloca_12 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
          %20 = vector.type_cast %alloca_13 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %20[%arg7] : memref<2xvector<3xi1>>
              %83 = vector.transfer_read %reinterpret_cast_21[%arg7, %c0], %c0_i32, %82 {in_bounds = [true]} : memref<?x?xi32, strided<[?, 1], offset: ?>>, vector<3xi32>
              memref.store %83, %19[%arg7] : memref<2xvector<3xi32>>
            } else {
              memref.store %cst_0, %19[%arg7] : memref<2xvector<3xi32>>
            }
          }
          %21 = memref.load %alloca_12[] : memref<vector<2x3xi32>>
          %22 = vector.create_mask %6, %4, %5 : vector<4x2x3xi1>
          %23 = vector.extract %17[0] : vector<3xi32> from vector<4x3xi32>
          %24 = vector.extract %13[0, 0] : i32 from vector<2x4xi32>
          %25 = vector.broadcast %24 : i32 to vector<3xi32>
          %26 = vector.extract %21[0] : vector<3xi32> from vector<2x3xi32>
          %27 = vector.extract %22[0, 0] : vector<3xi1> from vector<4x2x3xi1>
          %28 = arith.muli %25, %23 : vector<3xi32>
          %29 = arith.addi %28, %26 : vector<3xi32>
          %30 = arith.select %27, %29, %26 : vector<3xi1>, vector<3xi32>
          %31 = vector.extract %13[1, 0] : i32 from vector<2x4xi32>
          %32 = vector.broadcast %31 : i32 to vector<3xi32>
          %33 = vector.extract %21[1] : vector<3xi32> from vector<2x3xi32>
          %34 = vector.extract %22[0, 1] : vector<3xi1> from vector<4x2x3xi1>
          %35 = arith.muli %32, %23 : vector<3xi32>
          %36 = arith.addi %35, %33 : vector<3xi32>
          %37 = arith.select %34, %36, %33 : vector<3xi1>, vector<3xi32>
          %38 = vector.extract %17[1] : vector<3xi32> from vector<4x3xi32>
          %39 = vector.extract %13[0, 1] : i32 from vector<2x4xi32>
          %40 = vector.broadcast %39 : i32 to vector<3xi32>
          %41 = vector.extract %22[1, 0] : vector<3xi1> from vector<4x2x3xi1>
          %42 = arith.muli %40, %38 : vector<3xi32>
          %43 = arith.addi %42, %30 : vector<3xi32>
          %44 = arith.select %41, %43, %30 : vector<3xi1>, vector<3xi32>
          %45 = vector.extract %13[1, 1] : i32 from vector<2x4xi32>
          %46 = vector.broadcast %45 : i32 to vector<3xi32>
          %47 = vector.extract %22[1, 1] : vector<3xi1> from vector<4x2x3xi1>
          %48 = arith.muli %46, %38 : vector<3xi32>
          %49 = arith.addi %48, %37 : vector<3xi32>
          %50 = arith.select %47, %49, %37 : vector<3xi1>, vector<3xi32>
          %51 = vector.extract %17[2] : vector<3xi32> from vector<4x3xi32>
          %52 = vector.extract %13[0, 2] : i32 from vector<2x4xi32>
          %53 = vector.broadcast %52 : i32 to vector<3xi32>
          %54 = vector.extract %22[2, 0] : vector<3xi1> from vector<4x2x3xi1>
          %55 = arith.muli %53, %51 : vector<3xi32>
          %56 = arith.addi %55, %44 : vector<3xi32>
          %57 = arith.select %54, %56, %44 : vector<3xi1>, vector<3xi32>
          %58 = vector.extract %13[1, 2] : i32 from vector<2x4xi32>
          %59 = vector.broadcast %58 : i32 to vector<3xi32>
          %60 = vector.extract %22[2, 1] : vector<3xi1> from vector<4x2x3xi1>
          %61 = arith.muli %59, %51 : vector<3xi32>
          %62 = arith.addi %61, %50 : vector<3xi32>
          %63 = arith.select %60, %62, %50 : vector<3xi1>, vector<3xi32>
          %64 = vector.extract %17[3] : vector<3xi32> from vector<4x3xi32>
          %65 = vector.extract %13[0, 3] : i32 from vector<2x4xi32>
          %66 = vector.broadcast %65 : i32 to vector<3xi32>
          %67 = vector.extract %22[3, 0] : vector<3xi1> from vector<4x2x3xi1>
          %68 = arith.muli %66, %64 : vector<3xi32>
          %69 = arith.addi %68, %57 : vector<3xi32>
          %70 = arith.select %67, %69, %57 : vector<3xi1>, vector<3xi32>
          %71 = vector.insert %70, %cst_1 [0] : vector<3xi32> into vector<2x3xi32>
          %72 = vector.extract %13[1, 3] : i32 from vector<2x4xi32>
          %73 = vector.broadcast %72 : i32 to vector<3xi32>
          %74 = vector.extract %22[3, 1] : vector<3xi1> from vector<4x2x3xi1>
          %75 = arith.muli %73, %64 : vector<3xi32>
          %76 = arith.addi %75, %63 : vector<3xi32>
          %77 = arith.select %74, %76, %63 : vector<3xi1>, vector<3xi32>
          %78 = vector.insert %77, %71 [1] : vector<3xi32> into vector<2x3xi32>
          memref.store %18, %alloca_15[] : memref<vector<2x3xi1>>
          memref.store %78, %alloca_14[] : memref<vector<2x3xi32>>
          %79 = vector.type_cast %alloca_14 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
          %80 = vector.type_cast %alloca_15 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %79[%arg7] : memref<2xvector<3xi32>>
              %83 = memref.load %80[%arg7] : memref<2xvector<3xi1>>
              vector.transfer_write %82, %reinterpret_cast_21[%arg7, %c0], %83 {in_bounds = [true]} : vector<3xi32>, memref<?x?xi32, strided<[?, 1], offset: ?>>
            }
          }
        }
      }
    }
    %alloc_8 = memref.alloc(%dim_2, %dim_6) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %alloc, %alloc_8 : memref<?x?xi32> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim_2 step %c2 {
      scf.for %arg5 = %c0 to %dim_7 step %c3 {
        %alloca = memref.alloca() : memref<vector<2x3xi32>>
        %alloca_9 = memref.alloca() : memref<vector<2x3xi1>>
        %alloca_10 = memref.alloca() : memref<vector<2x3xi32>>
        %alloca_11 = memref.alloca() : memref<vector<2x3xi1>>
        %4 = affine.min #map(%arg4)[%dim_2]
        %5 = affine.min #map1(%arg5)[%dim_7]
        %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %arg3 : memref<?xi32, strided<[?], offset: ?>> -> memref<i32>, index, index, index
        %6 = affine.apply #map5()[%offset, %arg5, %strides]
        %reinterpret_cast = memref.reinterpret_cast %base_buffer to offset: [%6], sizes: [%5], strides: [%strides] : memref<i32> to memref<?xi32, strided<[?], offset: ?>>
        %7 = affine.apply #map4()[%arg4, %dim_6, %arg5]
        %reinterpret_cast_12 = memref.reinterpret_cast %alloc_8 to offset: [%7], sizes: [%4, %5], strides: [%dim_6, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        %8 = vector.create_mask %5 : vector<3xi1>
        %9 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_0) -> (vector<3xi32>) {
          %18 = vector.extractelement %8[%arg6 : index] : vector<3xi1>
          %19 = scf.if %18 -> (vector<3xi32>) {
            %20 = memref.load %reinterpret_cast[%arg6] : memref<?xi32, strided<[?], offset: ?>>
            %21 = vector.insertelement %20, %arg7[%arg6 : index] : vector<3xi32>
            scf.yield %21 : vector<3xi32>
          } else {
            scf.yield %arg7 : vector<3xi32>
          }
          scf.yield %19 : vector<3xi32>
        }
        %10 = vector.broadcast %9 : vector<3xi32> to vector<2x3xi32>
        %11 = vector.create_mask %4, %5 : vector<2x3xi1>
        memref.store %11, %alloca_9[] : memref<vector<2x3xi1>>
        %12 = vector.type_cast %alloca : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
        %13 = vector.type_cast %alloca_9 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
        scf.for %arg6 = %c0 to %c2 step %c1 {
          %18 = arith.cmpi sgt, %4, %arg6 : index
          scf.if %18 {
            %19 = memref.load %13[%arg6] : memref<2xvector<3xi1>>
            %20 = vector.transfer_read %reinterpret_cast_12[%arg6, %c0], %c0_i32, %19 {in_bounds = [true]} : memref<?x?xi32, strided<[?, 1], offset: ?>>, vector<3xi32>
            memref.store %20, %12[%arg6] : memref<2xvector<3xi32>>
          } else {
            memref.store %cst_0, %12[%arg6] : memref<2xvector<3xi32>>
          }
        }
        %14 = memref.load %alloca[] : memref<vector<2x3xi32>>
        %15 = arith.addi %14, %10 : vector<2x3xi32>
        memref.store %11, %alloca_11[] : memref<vector<2x3xi1>>
        memref.store %15, %alloca_10[] : memref<vector<2x3xi32>>
        %16 = vector.type_cast %alloca_10 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
        %17 = vector.type_cast %alloca_11 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
        scf.for %arg6 = %c0 to %c2 step %c1 {
          %18 = arith.cmpi sgt, %4, %arg6 : index
          scf.if %18 {
            %19 = memref.load %16[%arg6] : memref<2xvector<3xi32>>
            %20 = memref.load %17[%arg6] : memref<2xvector<3xi1>>
            vector.transfer_write %19, %reinterpret_cast_12[%arg6, %c0], %20 {in_bounds = [true]} : vector<3xi32>, memref<?x?xi32, strided<[?, 1], offset: ?>>
          }
        }
      }
    }
    return %alloc, %alloc_8 : memref<?x?xi32>, memref<?x?xi32>
  }
  func.func @last(%arg0: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg1: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg2: memref<?x?xi32, strided<[?, ?], offset: ?>>, %arg3: memref<?xi32, strided<[?], offset: ?>>) -> memref<?x?xi32> {
    %cst = arith.constant dense<0> : vector<4xi32>
    %cst_0 = arith.constant dense<0> : vector<3xi32>
    %cst_1 = arith.constant dense<0> : vector<2x3xi32>
    %c0_i32 = arith.constant 0 : i32
    %c4 = arith.constant 4 : index
    %c3 = arith.constant 3 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %dim = memref.dim %arg0, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_2 = memref.dim %arg2, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %0 = arith.cmpi eq, %dim, %dim_2 : index
    cf.assert %0, "M mismatch"
    %dim_3 = memref.dim %arg0, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_4 = memref.dim %arg1, %c0 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %1 = arith.cmpi eq, %dim_3, %dim_4 : index
    cf.assert %1, "K mismatch"
    %dim_5 = memref.dim %arg1, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %dim_6 = memref.dim %arg2, %c1 : memref<?x?xi32, strided<[?, ?], offset: ?>>
    %2 = arith.cmpi eq, %dim_5, %dim_6 : index
    cf.assert %2, "N mismatch"
    %dim_7 = memref.dim %arg3, %c0 : memref<?xi32, strided<[?], offset: ?>>
    %3 = arith.cmpi eq, %dim_5, %dim_7 : index
    cf.assert %3, "N mismatch"
    %alloc = memref.alloc(%dim_2, %dim_6) {alignment = 64 : i64} : memref<?x?xi32>
    memref.copy %arg2, %alloc : memref<?x?xi32, strided<[?, ?], offset: ?>> to memref<?x?xi32>
    scf.for %arg4 = %c0 to %dim step %c2 {
      scf.for %arg5 = %c0 to %dim_5 step %c3 {
        scf.for %arg6 = %c0 to %dim_3 step %c4 {
          %alloca = memref.alloca() : memref<vector<2x4xi32>>
          %alloca_8 = memref.alloca() : memref<vector<2x4xi1>>
          %alloca_9 = memref.alloca() : memref<vector<4x3xi32>>
          %alloca_10 = memref.alloca() : memref<vector<4x3xi1>>
          %alloca_11 = memref.alloca() : memref<vector<2x3xi32>>
          %alloca_12 = memref.alloca() : memref<vector<2x3xi1>>
          %alloca_13 = memref.alloca() : memref<vector<2x3xi32>>
          %alloca_14 = memref.alloca() : memref<vector<2x3xi1>>
          %4 = affine.min #map(%arg4)[%dim]
          %5 = affine.min #map1(%arg5)[%dim_5]
          %6 = affine.min #map2(%arg6)[%dim_3]
          %base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %arg0 : memref<?x?xi32, strided<[?, ?], offset: ?>> -> memref<i32>, index, index, index, index, index
          %7 = affine.apply #map3()[%offset, %arg4, %strides#0, %arg6, %strides#1]
          %reinterpret_cast = memref.reinterpret_cast %base_buffer to offset: [%7], sizes: [%4, %6], strides: [%strides#0, %strides#1] : memref<i32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
          %base_buffer_15, %offset_16, %sizes_17:2, %strides_18:2 = memref.extract_strided_metadata %arg1 : memref<?x?xi32, strided<[?, ?], offset: ?>> -> memref<i32>, index, index, index, index, index
          %8 = affine.apply #map3()[%offset_16, %arg6, %strides_18#0, %arg5, %strides_18#1]
          %reinterpret_cast_19 = memref.reinterpret_cast %base_buffer_15 to offset: [%8], sizes: [%6, %5], strides: [%strides_18#0, %strides_18#1] : memref<i32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
          %9 = affine.apply #map4()[%arg4, %dim_6, %arg5]
          %reinterpret_cast_20 = memref.reinterpret_cast %alloc to offset: [%9], sizes: [%4, %5], strides: [%dim_6, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
          %10 = vector.create_mask %4, %6 : vector<2x4xi1>
          memref.store %10, %alloca_8[] : memref<vector<2x4xi1>>
          %11 = vector.type_cast %alloca : memref<vector<2x4xi32>> to memref<2xvector<4xi32>>
          %12 = vector.type_cast %alloca_8 : memref<vector<2x4xi1>> to memref<2xvector<4xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %12[%arg7] : memref<2xvector<4xi1>>
              %83 = scf.for %arg8 = %c0 to %c4 step %c1 iter_args(%arg9 = %cst) -> (vector<4xi32>) {
                %84 = vector.extractelement %82[%arg8 : index] : vector<4xi1>
                %85 = scf.if %84 -> (vector<4xi32>) {
                  %86 = memref.load %reinterpret_cast[%arg7, %arg8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
                  %87 = vector.insertelement %86, %arg9[%arg8 : index] : vector<4xi32>
                  scf.yield %87 : vector<4xi32>
                } else {
                  scf.yield %arg9 : vector<4xi32>
                }
                scf.yield %85 : vector<4xi32>
              }
              memref.store %83, %11[%arg7] : memref<2xvector<4xi32>>
            } else {
              memref.store %cst, %11[%arg7] : memref<2xvector<4xi32>>
            }
          }
          %13 = memref.load %alloca[] : memref<vector<2x4xi32>>
          %14 = vector.create_mask %6, %5 : vector<4x3xi1>
          memref.store %14, %alloca_10[] : memref<vector<4x3xi1>>
          %15 = vector.type_cast %alloca_9 : memref<vector<4x3xi32>> to memref<4xvector<3xi32>>
          %16 = vector.type_cast %alloca_10 : memref<vector<4x3xi1>> to memref<4xvector<3xi1>>
          scf.for %arg7 = %c0 to %c4 step %c1 {
            %81 = arith.cmpi sgt, %6, %arg7 : index
            scf.if %81 {
              %82 = memref.load %16[%arg7] : memref<4xvector<3xi1>>
              %83 = scf.for %arg8 = %c0 to %c3 step %c1 iter_args(%arg9 = %cst_0) -> (vector<3xi32>) {
                %84 = vector.extractelement %82[%arg8 : index] : vector<3xi1>
                %85 = scf.if %84 -> (vector<3xi32>) {
                  %86 = memref.load %reinterpret_cast_19[%arg7, %arg8] : memref<?x?xi32, strided<[?, ?], offset: ?>>
                  %87 = vector.insertelement %86, %arg9[%arg8 : index] : vector<3xi32>
                  scf.yield %87 : vector<3xi32>
                } else {
                  scf.yield %arg9 : vector<3xi32>
                }
                scf.yield %85 : vector<3xi32>
              }
              memref.store %83, %15[%arg7] : memref<4xvector<3xi32>>
            } else {
              memref.store %cst_0, %15[%arg7] : memref<4xvector<3xi32>>
            }
          }
          %17 = memref.load %alloca_9[] : memref<vector<4x3xi32>>
          %18 = vector.create_mask %4, %5 : vector<2x3xi1>
          memref.store %18, %alloca_12[] : memref<vector<2x3xi1>>
          %19 = vector.type_cast %alloca_11 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
          %20 = vector.type_cast %alloca_12 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %20[%arg7] : memref<2xvector<3xi1>>
              %83 = vector.transfer_read %reinterpret_cast_20[%arg7, %c0], %c0_i32, %82 {in_bounds = [true]} : memref<?x?xi32, strided<[?, 1], offset: ?>>, vector<3xi32>
              memref.store %83, %19[%arg7] : memref<2xvector<3xi32>>
            } else {
              memref.store %cst_0, %19[%arg7] : memref<2xvector<3xi32>>
            }
          }
          %21 = memref.load %alloca_11[] : memref<vector<2x3xi32>>
          %22 = vector.create_mask %6, %4, %5 : vector<4x2x3xi1>
          %23 = vector.extract %17[0] : vector<3xi32> from vector<4x3xi32>
          %24 = vector.extract %13[0, 0] : i32 from vector<2x4xi32>
          %25 = vector.broadcast %24 : i32 to vector<3xi32>
          %26 = vector.extract %21[0] : vector<3xi32> from vector<2x3xi32>
          %27 = vector.extract %22[0, 0] : vector<3xi1> from vector<4x2x3xi1>
          %28 = arith.muli %25, %23 : vector<3xi32>
          %29 = arith.addi %28, %26 : vector<3xi32>
          %30 = arith.select %27, %29, %26 : vector<3xi1>, vector<3xi32>
          %31 = vector.extract %13[1, 0] : i32 from vector<2x4xi32>
          %32 = vector.broadcast %31 : i32 to vector<3xi32>
          %33 = vector.extract %21[1] : vector<3xi32> from vector<2x3xi32>
          %34 = vector.extract %22[0, 1] : vector<3xi1> from vector<4x2x3xi1>
          %35 = arith.muli %32, %23 : vector<3xi32>
          %36 = arith.addi %35, %33 : vector<3xi32>
          %37 = arith.select %34, %36, %33 : vector<3xi1>, vector<3xi32>
          %38 = vector.extract %17[1] : vector<3xi32> from vector<4x3xi32>
          %39 = vector.extract %13[0, 1] : i32 from vector<2x4xi32>
          %40 = vector.broadcast %39 : i32 to vector<3xi32>
          %41 = vector.extract %22[1, 0] : vector<3xi1> from vector<4x2x3xi1>
          %42 = arith.muli %40, %38 : vector<3xi32>
          %43 = arith.addi %42, %30 : vector<3xi32>
          %44 = arith.select %41, %43, %30 : vector<3xi1>, vector<3xi32>
          %45 = vector.extract %13[1, 1] : i32 from vector<2x4xi32>
          %46 = vector.broadcast %45 : i32 to vector<3xi32>
          %47 = vector.extract %22[1, 1] : vector<3xi1> from vector<4x2x3xi1>
          %48 = arith.muli %46, %38 : vector<3xi32>
          %49 = arith.addi %48, %37 : vector<3xi32>
          %50 = arith.select %47, %49, %37 : vector<3xi1>, vector<3xi32>
          %51 = vector.extract %17[2] : vector<3xi32> from vector<4x3xi32>
          %52 = vector.extract %13[0, 2] : i32 from vector<2x4xi32>
          %53 = vector.broadcast %52 : i32 to vector<3xi32>
          %54 = vector.extract %22[2, 0] : vector<3xi1> from vector<4x2x3xi1>
          %55 = arith.muli %53, %51 : vector<3xi32>
          %56 = arith.addi %55, %44 : vector<3xi32>
          %57 = arith.select %54, %56, %44 : vector<3xi1>, vector<3xi32>
          %58 = vector.extract %13[1, 2] : i32 from vector<2x4xi32>
          %59 = vector.broadcast %58 : i32 to vector<3xi32>
          %60 = vector.extract %22[2, 1] : vector<3xi1> from vector<4x2x3xi1>
          %61 = arith.muli %59, %51 : vector<3xi32>
          %62 = arith.addi %61, %50 : vector<3xi32>
          %63 = arith.select %60, %62, %50 : vector<3xi1>, vector<3xi32>
          %64 = vector.extract %17[3] : vector<3xi32> from vector<4x3xi32>
          %65 = vector.extract %13[0, 3] : i32 from vector<2x4xi32>
          %66 = vector.broadcast %65 : i32 to vector<3xi32>
          %67 = vector.extract %22[3, 0] : vector<3xi1> from vector<4x2x3xi1>
          %68 = arith.muli %66, %64 : vector<3xi32>
          %69 = arith.addi %68, %57 : vector<3xi32>
          %70 = arith.select %67, %69, %57 : vector<3xi1>, vector<3xi32>
          %71 = vector.insert %70, %cst_1 [0] : vector<3xi32> into vector<2x3xi32>
          %72 = vector.extract %13[1, 3] : i32 from vector<2x4xi32>
          %73 = vector.broadcast %72 : i32 to vector<3xi32>
          %74 = vector.extract %22[3, 1] : vector<3xi1> from vector<4x2x3xi1>
          %75 = arith.muli %73, %64 : vector<3xi32>
          %76 = arith.addi %75, %63 : vector<3xi32>
          %77 = arith.select %74, %76, %63 : vector<3xi1>, vector<3xi32>
          %78 = vector.insert %77, %71 [1] : vector<3xi32> into vector<2x3xi32>
          memref.store %18, %alloca_14[] : memref<vector<2x3xi1>>
          memref.store %78, %alloca_13[] : memref<vector<2x3xi32>>
          %79 = vector.type_cast %alloca_13 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
          %80 = vector.type_cast %alloca_14 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
          scf.for %arg7 = %c0 to %c2 step %c1 {
            %81 = arith.cmpi sgt, %4, %arg7 : index
            scf.if %81 {
              %82 = memref.load %79[%arg7] : memref<2xvector<3xi32>>
              %83 = memref.load %80[%arg7] : memref<2xvector<3xi1>>
              vector.transfer_write %82, %reinterpret_cast_20[%arg7, %c0], %83 {in_bounds = [true]} : vector<3xi32>, memref<?x?xi32, strided<[?, 1], offset: ?>>
            }
          }
        }
      }
    }
    scf.for %arg4 = %c0 to %dim_2 step %c2 {
      scf.for %arg5 = %c0 to %dim_7 step %c3 {
        %alloca = memref.alloca() : memref<vector<2x3xi32>>
        %alloca_8 = memref.alloca() : memref<vector<2x3xi1>>
        %alloca_9 = memref.alloca() : memref<vector<2x3xi32>>
        %alloca_10 = memref.alloca() : memref<vector<2x3xi1>>
        %4 = affine.min #map(%arg4)[%dim_2]
        %5 = affine.min #map1(%arg5)[%dim_7]
        %base_buffer, %offset, %sizes, %strides = memref.extract_strided_metadata %arg3 : memref<?xi32, strided<[?], offset: ?>> -> memref<i32>, index, index, index
        %6 = affine.apply #map5()[%offset, %arg5, %strides]
        %reinterpret_cast = memref.reinterpret_cast %base_buffer to offset: [%6], sizes: [%5], strides: [%strides] : memref<i32> to memref<?xi32, strided<[?], offset: ?>>
        %7 = affine.apply #map4()[%arg4, %dim_6, %arg5]
        %reinterpret_cast_11 = memref.reinterpret_cast %alloc to offset: [%7], sizes: [%4, %5], strides: [%dim_6, 1] : memref<?x?xi32> to memref<?x?xi32, strided<[?, 1], offset: ?>>
        %8 = vector.create_mask %5 : vector<3xi1>
        %9 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_0) -> (vector<3xi32>) {
          %18 = vector.extractelement %8[%arg6 : index] : vector<3xi1>
          %19 = scf.if %18 -> (vector<3xi32>) {
            %20 = memref.load %reinterpret_cast[%arg6] : memref<?xi32, strided<[?], offset: ?>>
            %21 = vector.insertelement %20, %arg7[%arg6 : index] : vector<3xi32>
            scf.yield %21 : vector<3xi32>
          } else {
            scf.yield %arg7 : vector<3xi32>
          }
          scf.yield %19 : vector<3xi32>
        }
        %10 = vector.broadcast %9 : vector<3xi32> to vector<2x3xi32>
        %11 = vector.create_mask %4, %5 : vector<2x3xi1>
        memref.store %11, %alloca_8[] : memref<vector<2x3xi1>>
        %12 = vector.type_cast %alloca : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
        %13 = vector.type_cast %alloca_8 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
        scf.for %arg6 = %c0 to %c2 step %c1 {
          %18 = arith.cmpi sgt, %4, %arg6 : index
          scf.if %18 {
            %19 = memref.load %13[%arg6] : memref<2xvector<3xi1>>
            %20 = vector.transfer_read %reinterpret_cast_11[%arg6, %c0], %c0_i32, %19 {in_bounds = [true]} : memref<?x?xi32, strided<[?, 1], offset: ?>>, vector<3xi32>
            memref.store %20, %12[%arg6] : memref<2xvector<3xi32>>
          } else {
            memref.store %cst_0, %12[%arg6] : memref<2xvector<3xi32>>
          }
        }
        %14 = memref.load %alloca[] : memref<vector<2x3xi32>>
        %15 = arith.addi %14, %10 : vector<2x3xi32>
        memref.store %11, %alloca_10[] : memref<vector<2x3xi1>>
        memref.store %15, %alloca_9[] : memref<vector<2x3xi32>>
        %16 = vector.type_cast %alloca_9 : memref<vector<2x3xi32>> to memref<2xvector<3xi32>>
        %17 = vector.type_cast %alloca_10 : memref<vector<2x3xi1>> to memref<2xvector<3xi1>>
        scf.for %arg6 = %c0 to %c2 step %c1 {
          %18 = arith.cmpi sgt, %4, %arg6 : index
          scf.if %18 {
            %19 = memref.load %16[%arg6] : memref<2xvector<3xi32>>
            %20 = memref.load %17[%arg6] : memref<2xvector<3xi1>>
            vector.transfer_write %19, %reinterpret_cast_11[%arg6, %c0], %20 {in_bounds = [true]} : vector<3xi32>, memref<?x?xi32, strided<[?, 1], offset: ?>>
          }
        }
      }
    }
    return %alloc : memref<?x?xi32>
  }
}
