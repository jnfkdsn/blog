#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace course {
unsigned removeZeros(func::FuncOp fn);
}
namespace {
// Store a number, never a pointer to an operation that could be erased.
struct AddCount {
  unsigned total = 0;
  explicit AddCount(Operation *root) {
    root->walk([&](arith::AddIOp) { ++total; });
  }
};

struct Audit : PassWrapper<Audit, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Audit)
  StringRef getArgument() const final { return "course-audit"; }
  StringRef getDescription() const final { return "Compare cached and fresh counts"; }
  void runOnOperation() override {
    auto fn = getOperation();
    if (fn.isExternal())
      return;
    bool hit = getCachedAnalysis<AddCount>().has_value();
    unsigned count = getAnalysis<AddCount>().total;
    unsigned fresh = AddCount(fn.getOperation()).total;
    llvm::errs() << fn.getSymName() << (hit ? " hit" : " build")
                 << " count=" << count << " fresh=" << fresh << "\n";
    if (count != fresh) {
      fn.emitError("stale AddCount");
      return signalPassFailure();
    }
    markAllAnalysesPreserved();
  }
};

// Negative control only. The edit is correct, the preservation claim is false.
struct Lie : PassWrapper<Lie, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Lie)
  StringRef getArgument() const final { return "course-lie"; }
  StringRef getDescription() const final { return "Test only: retain a stale count"; }
  void runOnOperation() override {
    course::removeZeros(getOperation());
    markAnalysesPreserved<AddCount>();
  }
};
} // namespace
void registerChecks() {
  PassRegistration<Audit>();
  PassRegistration<Lie>();
}
