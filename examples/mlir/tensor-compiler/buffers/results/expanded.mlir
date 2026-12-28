module {
  func.func @exp64(%arg0: f64) -> f64 {
    %0 = math.exp %arg0 : f64
    return %0 : f64
  }
  func.func @erf64(%arg0: f64) -> f64 {
    %0 = math.erf %arg0 : f64
    return %0 : f64
  }
  func.func @real(%arg0: f64, %arg1: f64, %arg2: f64, %arg3: f64) -> f64 {
    %0 = complex.create %arg0, %arg1 : complex<f64>
    %1 = complex.create %arg2, %arg3 : complex<f64>
    %2 = complex.re %0 : complex<f64>
    %3 = complex.im %0 : complex<f64>
    %4 = complex.re %1 : complex<f64>
    %5 = complex.im %1 : complex<f64>
    %6 = arith.mulf %2, %4 : f64
    %7 = arith.mulf %3, %5 : f64
    %8 = arith.subf %6, %7 : f64
    %9 = arith.mulf %3, %4 : f64
    %10 = arith.mulf %2, %5 : f64
    %11 = arith.addf %9, %10 : f64
    %12 = complex.create %8, %11 : complex<f64>
    %13 = complex.re %12 : complex<f64>
    return %13 : f64
  }
}
