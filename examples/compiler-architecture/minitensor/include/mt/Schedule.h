#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"

namespace mlir::mt {
// A root normally emits one tensor. A row region may also emit the column
// of quotients at the original return boundary. No IR is mutated.
struct Root {
  Operation *op;
  Operation *post = nullptr;   // bias added before this relu
  Operation *product = nullptr;
  Operation *rowDiv = nullptr;
  // Recovered two-pass sum-of-squares region. Preserve the real operands.
  Operation *rowRsqrt = nullptr;
  Value input, divisor, epsilon, gamma;
  bool emitRows = false;
  bool pack = false;
  bool tile = false;
  bool transposed = false;    // RHS is already [N,K]. Read it at [j,k].
};
struct Schedule {
  SmallVector<Root, 8> roots;
  DenseSet<Operation *> inlineMap;
  SmallVector<RankedTensorType> scratch;
  llvm::json::Object report;
};
Schedule select(func::FuncOp input, StringRef policy);
}
