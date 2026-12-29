#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::mt {
// In order: arguments, selected scratch buffers, one per return slot.
struct Buffers {
  SmallVector<Value> values;
  SmallVector<Value> outputs;
};
void place(func::FuncOp input, Buffers &buffers);
struct Schedule;
OwningOpRef<ModuleOp> lower(func::FuncOp input, const Schedule *plan = nullptr);
}
