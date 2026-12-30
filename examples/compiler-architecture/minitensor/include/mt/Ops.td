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
def RsqrtOp : TensorExpr<"rsqrt", (ins RankedTensorOf<[F32]>:$input)>;
def ReluOp : TensorExpr<"relu", (ins RankedTensorOf<[F32]>:$input)>;

class Pointwise<string name> : TensorExpr<name, (ins RankedTensorOf<[F32]>:$lhs,
                                                    RankedTensorOf<[F32]>:$rhs)>;
def AddOp : Pointwise<"add">;
def SubOp : Pointwise<"sub">;
def MulOp : Pointwise<"mul">;
def DivOp : Pointwise<"div">;
def ConstantOp : TensorExpr<"constant", (ins ElementsAttr:$value)>;
// Destination extents are part of the result type. Only the axis map is extra.
def BroadcastOp : TensorExpr<"broadcast_in_dim", (ins RankedTensorOf<[F32]>:$input,
                                                     DenseI64ArrayAttr:$dims)>;
class Reduction<string name> : TensorExpr<name, (ins RankedTensorOf<[F32]>:$input,
                                                    I64Attr:$axis, BoolAttr:$keepdims)>;
def SumOp : Reduction<"reduce_sum">;
def MaxOp : Reduction<"reduce_max">;
def TransposeOp : TensorExpr<"transpose", (ins RankedTensorOf<[F32]>:$input)>;
def ReshapeOp : TensorExpr<"reshape", (ins RankedTensorOf<[F32]>:$input)>;
