// A calibration on the separate max reduction, after lowering Linalg to SCF.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %loop = transform.structured.match ops{["scf.for"]} in %root
      : (!transform.any_op) -> !transform.op<"scf.for">
    transform.loop.unroll %loop {factor = 4} : !transform.op<"scf.for">
    transform.yield
  }
}
