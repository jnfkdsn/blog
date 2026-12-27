#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace course {
bool rightZero(arith::AddIOp op) {
  if (!op.getType().isSignlessInteger(32) ||
      op.getOverflowFlags() != arith::IntegerOverflowFlags::none)
    return false;
  auto c = op.getRhs().getDefiningOp<arith::ConstantIntOp>();
  return c && c.value() == 0;
}

// Postorder permits erasing the current operation. No other node is erased.
unsigned removeZeros(func::FuncOp fn) {
  IRRewriter rw(fn.getContext());
  unsigned removed = 0;
  fn.walk<WalkOrder::PostOrder>([&](arith::AddIOp op) {
    if (!rightZero(op))
      return;
    rw.replaceOp(op, op.getLhs());
    ++removed;
  });
  return removed;
}
} // namespace course

namespace {
struct Direct : PassWrapper<Direct, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Direct)
  StringRef getArgument() const final { return "course-direct"; }
  StringRef getDescription() const final { return "Replace unflagged i32 x + 0"; }
  void runOnOperation() override {
    if (!course::removeZeros(getOperation()))
      markAllAnalysesPreserved();
  }
};
} // namespace
void registerDirect() { PassRegistration<Direct>(); }
