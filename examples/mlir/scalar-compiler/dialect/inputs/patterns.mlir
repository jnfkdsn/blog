func.func @shared(%x: i32, %n: i32) -> (i32, i32, i32, i32, i32) {
  %z = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %root = my.add %x, %z : i32
  %consumer = my.add %root, %one : i32
  %again = my.add %root, %z : i32
  %left = my.add %z, %x : i32
  %unknown = my.add %x, %n : i32
  return %root, %consumer, %again, %left, %unknown : i32, i32, i32, i32, i32
}

// CHECK-LABEL: func.func @shared(
// CHECK-SAME: [[X:%[a-zA-Z0-9_]+]]: i32, [[N:%[a-zA-Z0-9_]+]]: i32
// CHECK-DAG: [[ZERO:%[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK-DAG: [[ONE:%[a-zA-Z0-9_]+]] = arith.constant 1 : i32
// CHECK-DAG: [[PLUS:%[a-zA-Z0-9_]+]] = my.add [[X]], [[ONE]] : i32
// CHECK-DAG: [[LEFT:%[a-zA-Z0-9_]+]] = my.add [[ZERO]], [[X]] : i32
// CHECK-DAG: [[SUM:%[a-zA-Z0-9_]+]] = my.add [[X]], [[N]] : i32
// CHECK: return [[X]], [[PLUS]], [[X]], [[LEFT]], [[SUM]] : i32, i32, i32, i32, i32
