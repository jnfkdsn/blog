module {
  func.func @broadcast(%arg0: tensor<?xindex>, %arg1: tensor<?xindex>) -> tensor<?xindex> {
    %0 = shape.const_witness true
    %1 = shape.is_broadcastable %arg0, %arg1 : tensor<?xindex>, tensor<?xindex>
    cf.assert %1, "required broadcastable shapes"
    %2 = shape.assuming %0 -> (tensor<?xindex>) {
      %3 = shape.broadcast %arg0, %arg1 : tensor<?xindex>, tensor<?xindex> -> tensor<?xindex>
      shape.assuming_yield %3 : tensor<?xindex>
    }
    return %2 : tensor<?xindex>
  }
}
