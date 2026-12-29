#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::mt {
// In order: arguments, one scratch buffer per expression, one per return slot.
struct Buffers {
  SmallVector<Value> values;
  SmallVector<Value> outputs;
};
void place(func::FuncOp input, Buffers &buffers);
OwningOpRef<ModuleOp> lower(func::FuncOp input);
}
