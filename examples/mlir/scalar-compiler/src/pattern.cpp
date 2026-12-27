#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
namespace course {
bool rightZero(arith::AddIOp op);
}
namespace {
struct RemoveZero : OpRewritePattern<arith::AddIOp> {
  explicit RemoveZero(MLIRContext *ctx) : OpRewritePattern(ctx, 1) {}
  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rw) const override {
    if (!course::rightZero(op))
      return rw.notifyMatchFailure(op, "expected an unflagged i32 add with RHS zero");
    rw.replaceOp(op, op.getLhs());
    return success();
  }
};

struct Trace : RewriterBase::Listener {
  unsigned attempts = 0, hits = 0;
  bool reportSlots = false;
  void notifyOperationModified(Operation *op) override {
    if (reportSlots)
      if (auto add = dyn_cast<arith::AddIOp>(op))
        llvm::errs() << "modified add, block inputs "
                     << isa<BlockArgument>(add.getLhs()) << ","
                     << isa<BlockArgument>(add.getRhs()) << "\n";
  }
  void notifyPatternEnd(const Pattern &, LogicalResult result) override {
    ++attempts;
    hits += succeeded(result);
  }
};

template <bool foldFirst, bool track = false>
struct Patterns : PassWrapper<Patterns<foldFirst, track>, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Patterns)
  StringRef getArgument() const final {
    if (track)
      return "course-track";
    return foldFirst ? "course-fold" : "course-pattern";
  }
  StringRef getDescription() const final { return "Measure a single greedy pattern"; }
  void runOnOperation() override {
    auto fn = this->getOperation();
    if (fn.isExternal())
      return;
    RewritePatternSet patterns(&this->getContext());
    patterns.add<RemoveZero>(&this->getContext());
    Trace trace;
    trace.reportSlots = track;
    GreedyRewriteConfig config;
    config.fold = foldFirst;
    config.cseConstants = false;
    config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
    config.listener = &trace;
    bool changed = false;
    if (failed(applyPatternsGreedily(fn, std::move(patterns), config, &changed))) {
      fn.emitError("did not reach a fixed point");
      return this->signalPassFailure();
    }
    if (track) {
      llvm::errs() << fn.getSymName() << " changed=" << changed << "\n";
      if (!changed)
        this->markAllAnalysesPreserved();
    }
    llvm::errs() << fn.getSymName() << " attempts=" << trace.attempts
                 << " hits=" << trace.hits << "\n";
  }
};
} // namespace
void registerPattern() {
  PassRegistration<Patterns<false>>();
  PassRegistration<Patterns<true>>();
  PassRegistration<Patterns<false, true>>();
}
