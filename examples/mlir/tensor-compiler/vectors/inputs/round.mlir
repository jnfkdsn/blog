func.func @sum(%x: memref<4xf32>) -> f32 attributes {llvm.emit_c_interface} {
  %i = arith.constant 0 : index
  %z = arith.constant 0.0 : f32
  %v = vector.load %x[%i] : memref<4xf32>, vector<4xf32>
  %s = vector.reduction <add>, %v, %z : vector<4xf32> into f32
  return %s : f32
}
func.func @pair(%x: memref<4xf32>) -> f32 attributes {llvm.emit_c_interface} {
  %i = arith.constant 0 : index
  %v = vector.load %x[%i] : memref<4xf32>, vector<4xf32>
  %a = vector.extract %v[0] : f32 from vector<4xf32>
  %b = vector.extract %v[1] : f32 from vector<4xf32>
  %c = vector.extract %v[2] : f32 from vector<4xf32>
  %d = vector.extract %v[3] : f32 from vector<4xf32>
  %ac = arith.addf %a, %c : f32
  %bd = arith.addf %b, %d : f32
  %s = arith.addf %ac, %bd : f32
  return %s : f32
}
func.func @separate(%a: f32, %b: f32, %c: f32) -> f32 attributes {llvm.emit_c_interface} {
  %p = arith.mulf %a, %b : f32
  %s = arith.addf %p, %c : f32
  return %s : f32
}
func.func @single(%a: f32, %b: f32, %c: f32) -> f32 attributes {llvm.emit_c_interface} {
  %s = math.fma %a, %b, %c : f32
  return %s : f32
}
