module {
  func.func @steps() -> tensor<2xi32> {
    %t = arith.constant dense_resource<steps> : tensor<2xi32>
    return %t : tensor<2xi32>
  }
}
{-#
  dialect_resources: {
    builtin: {
      steps: "0x040000000400000001000000"
    }
  }
#-}
