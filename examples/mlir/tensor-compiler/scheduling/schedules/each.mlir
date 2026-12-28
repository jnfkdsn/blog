module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %functions = transform.structured.match ops{["func.func"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.foreach %functions : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %consumer = transform.structured.match ops{["linalg.generic"]} in %f
        : (!transform.any_op) -> !transform.any_op
      %local, %outer, %inner = transform.structured.tile_using_for %consumer tile_sizes [2, 3]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      %producer = transform.structured.match ops{["linalg.matmul"]} in %f
        : (!transform.any_op) -> !transform.any_op
      %fused, %changed = transform.structured.fuse_into_containing_op %producer into %inner
        : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
    transform.yield
  }
}
