func.func @exp64(%x: f64) -> f64 {
  %y = math.exp %x : f64
  return %y : f64
}
func.func @erf64(%x: f64) -> f64 {
  %y = math.erf %x : f64
  return %y : f64
}
// Observe just the real part of a complex product.
func.func @real(%a: f64, %b: f64, %c: f64, %d: f64) -> f64 {
  %p = complex.create %a, %b : complex<f64>
  %q = complex.create %c, %d : complex<f64>
  %r = complex.mul %p, %q : complex<f64>
  %v = complex.re %r : complex<f64>
  return %v : f64
}
