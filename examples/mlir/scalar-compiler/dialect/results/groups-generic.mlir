"builtin.module"() ({
  "func.func"() <{function_type = (i32, i32, i32) -> (i32, i32, i32, i32, i32, i32), sym_name = "groups"}> ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: i32):
    %0 = "my.weighted_sum"(%arg0, %arg2, %arg1) <{operandSegmentSizes = array<i32: 1, 1, 1>, scale = 1 : i32}> {course.note = "keep"} : (i32, i32, i32) -> i32
    %1 = "my.weighted_sum"() <{operandSegmentSizes = array<i32: 0, 0, 0>, scale = 2 : i32}> : () -> i32
    %2:3 = "my.group_sum"(%arg0, %arg1, %arg2) <{groupSizes = array<i32: 1, 0, 2>}> : (i32, i32, i32) -> (i32, i32, i32)
    %3 = "my.identity"(%arg0) {course.tag = "v"} : (i32) -> i32
    "func.return"(%0, %1, %2#0, %2#1, %2#2, %3) : (i32, i32, i32, i32, i32, i32) -> ()
  }) : () -> ()
}) : () -> ()
