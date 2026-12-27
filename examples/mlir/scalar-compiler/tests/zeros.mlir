// CHECK-LABEL: func.func @twice(
// CHECK-SAME: [[X:%[a-zA-Z0-9_]+]]: i32
// CHECK-NOT: arith.addi
// CHECK: [[R:%[a-zA-Z0-9_]+]] = arith.addi [[X]], [[X]] : i32
// CHECK-NOT: arith.addi
// CHECK: return [[R]] : i32
func.func @twice(%x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %a = arith.addi %x, %zero : i32
  %r = arith.addi %a, %a : i32
  return %r : i32
}

// CHECK-LABEL: func.func @many(
// CHECK-SAME: [[V:%[a-zA-Z0-9_]+]]: i32
// CHECK-NOT: arith.addi
// CHECK: [[D:%[a-zA-Z0-9_]+]] = arith.addi [[V]], [[V]] : i32
// CHECK-NEXT: return [[D]], [[V]] : i32, i32
func.func @many(%x: i32) -> (i32, i32) {
  %zero = arith.constant 0 : i32
  %a = arith.addi %x, %zero : i32
  %r = arith.addi %a, %a : i32
  return %r, %a : i32, i32
}

// CHECK-LABEL: func.func @boundary(
// CHECK-SAME: [[I:%[a-zA-Z0-9_]+]]: i32, [[J:%[a-zA-Z0-9_]+]]: i64
// CHECK-DAG: [[ZERO:%[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK-DAG: [[ONE:%[a-zA-Z0-9_]+]] = arith.constant 1 : i32
// CHECK-DAG: [[WIDE:%[a-zA-Z0-9_]+]] = arith.constant 0 : i64
// CHECK: [[A:%[a-zA-Z0-9_]+]] = arith.addi [[ZERO]], [[I]] : i32
// CHECK-NEXT: [[B:%[a-zA-Z0-9_]+]] = arith.addi [[I]], [[ONE]] : i32
// CHECK-NEXT: [[C:%[a-zA-Z0-9_]+]] = arith.addi [[I]], [[ZERO]] overflow<nsw> : i32
// CHECK-NEXT: [[E:%[a-zA-Z0-9_]+]] = arith.addi [[J]], [[WIDE]] : i64
// CHECK-NEXT: return [[A]], [[B]], [[C]], [[E]] : i32, i32, i32, i64
func.func @boundary(%x: i32, %y: i64) -> (i32, i32, i32, i64) {
  %z = arith.constant 0 : i32
  %o = arith.constant 1 : i32
  %w = arith.constant 0 : i64
  %a = arith.addi %z, %x : i32
  %b = arith.addi %x, %o : i32
  %c = arith.addi %x, %z overflow<nsw> : i32
  %d = arith.addi %y, %w : i64
  return %a, %b, %c, %d : i32, i32, i32, i64
}
