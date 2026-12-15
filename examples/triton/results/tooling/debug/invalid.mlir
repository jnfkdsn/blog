// RUN: triton-opt %s --canonicalize | FileCheck %s
module {
  // CHECK-LABEL: tt.func public @row_id
  // CHECK: %[[ID:[a-zA-Z0-9_]+]] = tt.get_program_id x
  // CHECK-NOT: arith.addi
  // CHECK: tt.return %[[ID]] : i32
  tt.func public @row_id() -> i32 {
    %id = tt.get_program_id x : i32
    %zero = arith.constant 0 : i32
    %offset = arith.addi %id, %zero : i64
    tt.return %offset : i32
  }
}
