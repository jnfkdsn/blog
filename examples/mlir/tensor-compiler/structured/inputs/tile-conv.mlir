module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %conv = transform.structured.match ops{["linalg.conv_1d_nwc_wcf"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %t, %w, %f, %r, %c = transform.structured.tile_using_for %conv tile_sizes [0, 8, 32, 1, 8]
        : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op,
                                  !transform.any_op, !transform.any_op)
    transform.yield
  }
}
