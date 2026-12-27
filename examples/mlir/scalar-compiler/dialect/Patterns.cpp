#include "MyOps.h"
#include "mlir/Dialect/PDL/IR/PDL.h"
#include "mlir/Dialect/PDLInterp/IR/PDLInterp.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/CommandLine.h"
using namespace mlir;

namespace {
llvm::cl::opt<std::string> pdlFile("my-pdl-file", llvm::cl::desc("PDL module"));
#include "MyPatterns.inc"

struct RightZero : OpRewritePattern<my::AddOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(my::AddOp op, PatternRewriter &rw) const override {
    if (!matchPattern(op.getRhs(), m_Zero()))
      return failure();
    rw.replaceOp(op, op.getLhs());
    return success();
  }
};

struct Patterns : PassWrapper<Patterns, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Patterns)
  Patterns() = default;
  Patterns(const Patterns &other) : PassWrapper(other) {}
  StringRef getArgument() const final { return "my-patterns"; }
  StringRef getDescription() const final { return "Remove a zero right operand"; }
  Option<std::string> kind{*this, "kind", llvm::cl::init("cpp")};
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<pdl::PDLDialect, pdl_interp::PDLInterpDialect>();
  }
  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    if (kind == "cpp") {
      patterns.add<RightZero>(&getContext());
    } else if (kind == "drr") {
      populateWithGenerated(patterns);
    } else if (kind == "pdl") {
      auto module = parseSourceFile<ModuleOp>(pdlFile, &getContext());
      if (!module) return signalPassFailure();
      PDLPatternModule pdl(std::move(module));
      pdl.registerConstraintFunction("IsZero", [](PatternRewriter &, Value v) {
        return success(matchPattern(v, m_Zero()));
      });
      patterns.add(std::move(pdl));
    } else {
      getOperation().emitError("expected cpp, drr or pdl");
      return signalPassFailure();
    }
    GreedyRewriteConfig config;
    config.fold = false;
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};
} // namespace
void registerPatterns() { PassRegistration<Patterns>(); }
