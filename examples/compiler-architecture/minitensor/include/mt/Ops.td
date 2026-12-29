include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def MT_Dialect : Dialect {
  let name = "mt";
  let cppNamespace = "::mlir::mt";
}
class TensorExpr<string name, dag args> : Op<MT_Dialect, name, [Pure]> {
  let arguments = args;
  let results = (outs RankedTensorOf<[F32]>:$result);
  let hasVerifier = 1;
}
def MatmulOp : TensorExpr<"matmul", (ins RankedTensorOf<[F32]>:$lhs,
                                        RankedTensorOf<[F32]>:$rhs)>;
def BiasAddOp : TensorExpr<"bias_add", (ins RankedTensorOf<[F32]>:$input,
                                           RankedTensorOf<[F32]>:$bias)>;
def ReluOp : TensorExpr<"relu", (ins RankedTensorOf<[F32]>:$input)>;
