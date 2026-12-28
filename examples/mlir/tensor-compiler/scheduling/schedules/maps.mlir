module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %functions = transform.structured.match ops{["func.func"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.foreach %functions : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %consumer = transform.structured.match ops{["linalg.generic"]} in %f
        : (!transform.any_op) -> !transform.any_op
      %local, %inner = transform.course.tile_map %consumer [2, 3]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
    transform.yield
  }
}
