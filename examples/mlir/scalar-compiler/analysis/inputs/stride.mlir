// At most one trip. Observe the low four bits after zero or one trip.
func.func @stride(%again: i1, %x: i32) -> i32 {
  %seed = arith.constant 32 : i32
  %step = arith.constant 8 : i32
  %mask = arith.constant 15 : i32
  cf.br ^head(%seed, %again : i32, i1)
^head(%t: i32, %go: i1):
  %low = arith.andi %t, %mask : i32
  cf.cond_br %go, ^body, ^exit
^body:
  %next = arith.addi %t, %step : i32
  %stop = arith.constant false
  cf.br ^head(%next, %stop : i32, i1)
^exit:
  return %low : i32
}
