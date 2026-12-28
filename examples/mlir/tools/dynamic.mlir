irdl.dialect @my {
  irdl.operation @advance {
    %i = irdl.is i32
    %n = irdl.base "#builtin.integer"
    %s = irdl.base "#builtin.integer"
    irdl.operands(base: %i)
    irdl.attributes {"count" = %n, "step" = %s}
    irdl.results(result: %i)
  }
}
