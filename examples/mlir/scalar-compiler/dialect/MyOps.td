#ifndef MY_OPS_TD
#define MY_OPS_TD
include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
def My_Dialect : Dialect {
 let name = "my";
 let cppNamespace = "::mlir::my";
 let usePropertiesForAttributes = 1;
 let useDefaultTypePrinterParser = 1;
 let useDefaultAttributePrinterParser = 1;
}

def StaticBounds : OpInterface<"StaticBounds"> {
 let cppNamespace = "::mlir::my";
 let methods = [
  InterfaceMethod<"Inclusive signed lower bound of the result.", "int64_t", "getMinimum">,
  InterfaceMethod<"Inclusive signed upper bound of the result.", "int64_t", "getMaximum">
 ];
}

def ClampOp : Op<My_Dialect, "clamp", [Pure, DeclareOpInterfaceMethods<StaticBounds>]> {
 let arguments = (ins I32:$input, I32Attr:$lower, I32Attr:$upper);
 let results = (outs I32:$result);
 let assemblyFormat = "$input `bounds` `(` $lower `,` $upper `)` attr-dict `:` type($result)";
 let hasVerifier = 1;
}

def RangeType : TypeDef<My_Dialect, "Range"> {
 let mnemonic = "range";
 let parameters = (ins "int64_t":$lower, "int64_t":$upper);
 let assemblyFormat = "`<` $lower `,` $upper `>`";
 let genVerifyDecl = 1;
}

def BoundsAttr : AttrDef<My_Dialect, "Bounds"> {
 let mnemonic = "bounds";
 let parameters = (ins "int64_t":$lower, "int64_t":$upper);
 let assemblyFormat = "`<` $lower `,` $upper `>`";
 let genVerifyDecl = 1;
}

def LimitOp : Op<My_Dialect, "limit", [Pure, DeclareOpInterfaceMethods<StaticBounds>]> {
 let summary = "Clamp an i32 and return a range-refined integer value";
 let arguments = (ins I32:$input, BoundsAttr:$bounds);
 let results = (outs RangeType:$result);
 let assemblyFormat = "$input `bounds` `(` $bounds `)` attr-dict `:` type($result)";
 let hasVerifier = 1;
}
// A deliberately conservative representation of the same scalar clamp semantics.
def OpaqueClampOp : Op<My_Dialect, "opaque_clamp"> {
 let arguments = (ins I32:$input, I32Attr:$lower, I32Attr:$upper);
 let results = (outs I32:$result);
 let hasVerifier = 1;
}
def AddOp : Op<My_Dialect,"add",[Pure]> {
 let arguments=(ins I32:$lhs,I32:$rhs);
 let results=(outs I32:$result);
 let assemblyFormat="$lhs `,` $rhs attr-dict `:` type($result)";
}
def IdentityOp : Op<My_Dialect, "identity", [Pure]> {
 let arguments = (ins I32:$input);
 let results = (outs I32:$result);
 let hasCustomAssemblyFormat = 1;
}
def TileInfo : TypeInterface<"TileInfo"> {
  let cppNamespace = "::mlir::my";
  let methods = [InterfaceMethod<"Contiguous f32 payload bytes; excludes alignment padding",
    "int64_t", "getPayloadBytes">];
}
def TileType : TypeDef<My_Dialect, "Tile", [DeclareTypeInterfaceMethods<TileInfo>]> {
  let mnemonic = "tile";
  let parameters = (ins ArrayRefParameter<"int64_t">:$shape);
  let assemblyFormat = "`<` `[` $shape `]` `>`";
  let genVerifyDecl = 1;
}
def WeightedSumOp : Op<My_Dialect, "weighted_sum", [Pure, AttrSizedOperandSegments]> {
  let arguments = (ins Variadic<I32>:$inputs, Variadic<I32>:$weights, Optional<I32>:$seed,
                       DefaultValuedAttr<I32Attr, "1">:$scale);
  let results = (outs I32:$result);
  let hasVerifier = 1;
  let assemblyFormat = "`inputs` `(` $inputs `)` `weights` `(` $weights `)` (`seed` $seed^)? attr-dict";
}
def GroupSumOp : Op<My_Dialect, "group_sum", [Pure]> {
  let arguments = (ins VariadicOfVariadic<I32, "groupSizes">:$groups, DenseI32ArrayAttr:$groupSizes);
  let results = (outs Variadic<I32>:$results);
  let hasVerifier = 1;
}
def AddOneOp : Op<My_Dialect, "add_one", [Pure, SameOperandsAndResultType,
    DeclareOpInterfaceMethods<InferTypeOpInterface>,
    DeclareOpInterfaceMethods<ReifyRankedShapedTypeOpInterface>]> {
  let summary = "Return input+1";
  let arguments = (ins RankedTensorOf<[F32]>:$input);
  let results = (outs RankedTensorOf<[F32]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$input attr-dict `:` type($result)";
}
def ScopeOp : Op<My_Dialect, "scope", [SingleBlock, IsolatedFromAbove,
    RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getEntrySuccessorOperands"]>]> {
  let summary = "Execute unless the guard is false, otherwise return the input";
  let arguments = (ins I32:$input, Optional<I1>:$guard);
  let results = (outs I32:$result);
  let regions = (region AnyRegion:$body);
  let hasRegionVerifier = 1;
}
def YieldOp : Op<My_Dialect, "yield", [Pure, ReturnLike, Terminator, HasParent<"ScopeOp">]> {
  let arguments = (ins I32:$value);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}
// Consumers for the conversion experiments. The pair has exactly two i32s.
def AsIntOp : Op<My_Dialect, "as_int", [Pure]> {
 let arguments = (ins RangeType:$input);
 let results = (outs I32:$result);
 let assemblyFormat = "$input attr-dict `:` type($input)";
}
def MyPair : Type<CPred<"::llvm::isa<::mlir::TupleType>($_self) && "
    "::llvm::cast<::mlir::TupleType>($_self).size() == 2 && "
    "::llvm::cast<::mlir::TupleType>($_self).getType(0).isSignlessInteger(32) && "
    "::llvm::cast<::mlir::TupleType>($_self).getType(1).isSignlessInteger(32)">,
    "a pair of i32">;
def PackOp : Op<My_Dialect, "pack", [Pure]> {
 let arguments = (ins I32:$first, I32:$second);
 let results = (outs MyPair:$result);
 let assemblyFormat = "$first `,` $second attr-dict `:` type($result)";
}
class Project<string name> : Op<My_Dialect, name, [Pure]> {
 let arguments = (ins MyPair:$input);
 let results = (outs I32:$result);
 let assemblyFormat = "$input attr-dict `:` type($input)";
}
def FirstOp : Project<"first">;
def SecondOp : Project<"second">;
#endif
