include "mlir/Dialect/Transform/IR/TransformDialect.td"
include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def CourseTileMapOp : Op<Transform_Dialect, "course.tile_map",
    [DeclareOpInterfaceMethods<TransformOpInterface>,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Tile one two-dimensional integer map with positive tile sizes";
  let arguments = (ins TransformHandleTypeInterface:$target,
                       I64Attr:$rows, I64Attr:$cols);
  let results = (outs TransformHandleTypeInterface:$local,
                      TransformHandleTypeInterface:$inner);
  let assemblyFormat = "$target `[` $rows `,` $cols `]` attr-dict `:` "
                       "functional-type(operands, results)";
}
