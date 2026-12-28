module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %consumer = transform.structured.match ops{["linalg.generic"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %alias = transform.structured.match ops{["linalg.generic"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %child = transform.structured.match ops{["arith.muli"]} in %root
      : (!transform.any_op) -> !transform.any_op
    %local, %outer, %inner = transform.structured.tile_using_for %consumer tile_sizes [2, 3]
      : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.print %local : !transform.any_op
    transform.yield
  }
}
