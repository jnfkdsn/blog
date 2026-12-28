include "mlir/IR/OpBase.td"

def Lesson_Dialect : Dialect {
  let name = "lesson";
  let cppNamespace = "::mlir::lesson";
}

// A checked operation. Incompatible shapes are an error even for unused results.
def MatmulBiasOp : Op<Lesson_Dialect, "matmul_bias"> {
  let summary = "Checked i32 contraction with an initial value and a column bias";
  let arguments = (ins AnyRankedTensor:$a, AnyRankedTensor:$b,
                       AnyRankedTensor:$init, AnyRankedTensor:$bias);
  let results = (outs AnyRankedTensor:$product, AnyRankedTensor:$shifted);
  let hasVerifier = 1;
}
