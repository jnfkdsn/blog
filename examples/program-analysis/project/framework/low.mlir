module {
  func.func @same(%cond: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 7 : i32
    %one = arith.constant 1 : i32
    %s = scf.if %cond -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
  func.func @odd(%cond: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 9 : i32
    %one = arith.constant 1 : i32
    %s = scf.if %cond -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
  func.func @mixed(%cond: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 8 : i32
    %one = arith.constant 1 : i32
    %s = scf.if %cond -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
  func.func @dead(%cond: i1) -> i32 {
    %a = arith.constant 7 : i32
    %b = arith.constant 8 : i32
    %one = arith.constant 1 : i32
    %yes = arith.constant true
    %s = scf.if %yes -> i32 {
      scf.yield %a : i32
    } else {
      scf.yield %b : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
  func.func @step1(%times: index) -> i32 {
    %a = arith.constant 7 : i32
    %d = arith.constant 1 : i32
    %one = arith.constant 1 : i32
    %i = arith.constant 0 : index
    %inc = arith.constant 1 : index
    %s = scf.for %j = %i to %times step %inc iter_args(%x = %a) -> (i32) {
      %next = arith.addi %x, %d : i32
      scf.yield %next : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
  func.func @step2(%times: index) -> i32 {
    %a = arith.constant 7 : i32
    %d = arith.constant 2 : i32
    %one = arith.constant 1 : i32
    %i = arith.constant 0 : index
    %inc = arith.constant 1 : index
    %s = scf.for %j = %i to %times step %inc iter_args(%x = %a) -> (i32) {
      %next = arith.addi %x, %d : i32
      scf.yield %next : i32
    }
    %bit = arith.andi %s, %one : i32
    return %bit : i32
  }
}
