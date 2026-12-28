module {
  func.func @full(%arg0: vector<2x4xi32>, %arg1: vector<4x3xi32>, %arg2: vector<2x3xi32>) -> vector<2x3xi32> {
    %cst = arith.constant dense<0> : vector<2x3xi32>
    %0 = vector.transpose %arg1, [1, 0] : vector<4x3xi32> to vector<3x4xi32>
    %1 = vector.extract %arg0[0] : vector<4xi32> from vector<2x4xi32>
    %2 = vector.extract %0[0] : vector<4xi32> from vector<3x4xi32>
    %3 = arith.muli %1, %2 : vector<4xi32>
    %4 = vector.reduction <add>, %3 : vector<4xi32> into i32
    %5 = vector.insert %4, %cst [0, 0] : i32 into vector<2x3xi32>
    %6 = vector.extract %0[1] : vector<4xi32> from vector<3x4xi32>
    %7 = arith.muli %1, %6 : vector<4xi32>
    %8 = vector.reduction <add>, %7 : vector<4xi32> into i32
    %9 = vector.insert %8, %5 [0, 1] : i32 into vector<2x3xi32>
    %10 = vector.extract %0[2] : vector<4xi32> from vector<3x4xi32>
    %11 = arith.muli %1, %10 : vector<4xi32>
    %12 = vector.reduction <add>, %11 : vector<4xi32> into i32
    %13 = vector.insert %12, %9 [0, 2] : i32 into vector<2x3xi32>
    %14 = vector.extract %arg0[1] : vector<4xi32> from vector<2x4xi32>
    %15 = arith.muli %14, %2 : vector<4xi32>
    %16 = vector.reduction <add>, %15 : vector<4xi32> into i32
    %17 = vector.insert %16, %13 [1, 0] : i32 into vector<2x3xi32>
    %18 = arith.muli %14, %6 : vector<4xi32>
    %19 = vector.reduction <add>, %18 : vector<4xi32> into i32
    %20 = vector.insert %19, %17 [1, 1] : i32 into vector<2x3xi32>
    %21 = arith.muli %14, %10 : vector<4xi32>
    %22 = vector.reduction <add>, %21 : vector<4xi32> into i32
    %23 = vector.insert %22, %20 [1, 2] : i32 into vector<2x3xi32>
    %24 = arith.addi %23, %arg2 : vector<2x3xi32>
    return %24 : vector<2x3xi32>
  }
}
