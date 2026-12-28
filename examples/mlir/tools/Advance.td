include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def My_Dialect : Dialect {
  let name = "my";
  let cppNamespace = "::mlir::my";
  // Both schemas use the attribute dictionary as their wire representation.
  let usePropertiesForAttributes = 0;
}
def AdvanceOp : Op<My_Dialect, "advance", [Pure]> {
  let summary = "Advance an i32 coordinate by count * step, modulo 2^32";
  let arguments = (ins I32:$base, I32Attr:$count, OptionalAttr<I32Attr>:$step);
  let results = (outs I32:$result);
  let hasVerifier = 1;
}
