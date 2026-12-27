func.func @revisit(%x: i32, %n: i32) -> (i32, i32, i32) {
  %z = arith.constant 0 : i32
  %a = my.add %z, %z : i32
  %b = my.add %x, %a : i32
  %c = my.add %a, %n : i32
  return %a, %b, %c : i32, i32, i32
}

// CHECK-LABEL: func.func @revisit(
// CHECK-SAME: [[X:%[a-zA-Z0-9_]+]]: i32, [[N:%[a-zA-Z0-9_]+]]: i32
// CHECK-DAG: [[ZERO:%[a-zA-Z0-9_]+]] = arith.constant 0 : i32
// CHECK: [[R:%[a-zA-Z0-9_]+]] = my.add [[ZERO]], [[N]] : i32
// CHECK: return [[ZERO]], [[X]], [[R]] : i32, i32, i32
