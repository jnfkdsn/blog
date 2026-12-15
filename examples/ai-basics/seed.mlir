// sum consumes 0, 1 or 2 entries of [2^24, -2^24]. There is one loop carry.
func.func private @sum(%n: index, %init: f32) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 16777216.0 : f32
  %b = arith.constant -16777216.0 : f32
  %total = scf.for %k = %c0 to %n step %c1
      iter_args(%s = %init) -> (f32) {
    %first = arith.cmpi eq, %k, %c0 : index
    %term = arith.select %first, %a, %b : f32
    %next = arith.addf %s, %term : f32
    scf.yield %next : f32
  }
  return %total : f32
}

func.func @bias_last() -> f32 {
  %n = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %s = func.call @sum(%n, %zero) : (index, f32) -> f32
  %r = arith.addf %s, %one : f32
  return %r : f32
}

func.func @bias_first() -> f32 {
  %n = arith.constant 2 : index
  %one = arith.constant 1.0 : f32
  %r = func.call @sum(%n, %one) : (index, f32) -> f32
  return %r : f32
}

func.func @empty() -> f32 {
  %n = arith.constant 0 : index
  %one = arith.constant 1.0 : f32
  %r = func.call @sum(%n, %one) : (index, f32) -> f32
  return %r : f32
}
