module {
  pdl.pattern @RemoveRightZero : benefit(0) {
    %0 = operand
    %1 = operand
    apply_native_constraint "IsZero"(%1 : !pdl.value)
    %2 = types
    %3 = operation "my.add"(%0, %1 : !pdl.value, !pdl.value)  -> (%2 : !pdl.range<type>)
    rewrite %3 {
      replace %3 with(%0 : !pdl.value)
    }
  }
}
