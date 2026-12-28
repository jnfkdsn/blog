module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %all = transform.structured.match ops{["arith.addi"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %a, %b = transform.split_handle %all
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
    transform.print %a : !transform.any_op
    transform.print %b : !transform.any_op
    transform.apply_cse to %root : !transform.any_op
    transform.print %a : !transform.any_op
    transform.print %b : !transform.any_op
    transform.yield
  }
}
