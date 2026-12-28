module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %f = transform.structured.match ops{["func.func"]} in %root
      : (!transform.any_op) -> !transform.any_op
    transform.alternatives %f : !transform.any_op {
    ^bb0(%arg: !transform.any_op):
      %consumer = transform.structured.match ops{["linalg.generic"]} in %arg
        : (!transform.any_op) -> !transform.any_op
      %local, %inner = transform.course.tile_map %consumer [2, 3]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      %p = transform.structured.match ops{["linalg.matmul"]} in %arg
        : (!transform.any_op) -> !transform.any_op
      %bad, %unused = transform.course.tile_map %p [2, 3]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }, {
    ^bb1(%other: !transform.any_op):
      %consumer = transform.structured.match ops{["linalg.generic"]} in %other
        : (!transform.any_op) -> !transform.any_op
      %local, %inner = transform.course.tile_map %consumer [1, 5]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
    transform.yield
  }
}
