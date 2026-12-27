"builtin.module"() ({
  "func.func"() <{function_type = (i32) -> i32, sym_name = "apply"}> ({
  ^bb0(%arg1: i32):
    %3 = "my.clamp"(%arg1) <{lower = -4 : i32, upper = 7 : i32}> : (i32) -> i32
    "func.return"(%3) : (i32) -> ()
  }) : () -> ()
  "func.func"() <{function_type = (i32) -> (), sym_name = "unused"}> ({
  ^bb0(%arg0: i32):
    %0 = "my.clamp"(%arg0) <{lower = -4 : i32, upper = 7 : i32}> : (i32) -> i32
    %1 = "my.opaque_clamp"(%arg0) <{lower = -4 : i32, upper = 7 : i32}> : (i32) -> i32
    %2 = "my.limit"(%arg0) <{bounds = #my.bounds<-4, 7>}> : (i32) -> !my.range<-4, 7>
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
