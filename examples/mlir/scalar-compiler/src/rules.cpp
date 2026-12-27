// Compare four rule sets on one unflagged i8 operation, MLIR 20.1.8.
// No canonicalization patterns. Bound BOTH worklist rewrites and iterations.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <string>
#include <type_traits>
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
namespace {
using Add = arith::AddIOp;
using Mul = arith::MulIOp;
using Shl = arith::ShLIOp;

template <typename Before, typename After>
struct Double : OpRewritePattern<Before> {
  Double(MLIRContext *ctx, unsigned benefit, std::string &trace)
      : OpRewritePattern<Before>(ctx, benefit), trace(trace) {}
  std::string &trace;

  LogicalResult matchAndRewrite(Before op, PatternRewriter &rw) const override {
    if (!op.getType().isSignlessInteger(8) ||
        op.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      return failure();
    if constexpr (std::is_same_v<Before, Add>) {
      if (op.getLhs() != op.getRhs())
        return failure();
    } else {
      auto c = op.getRhs().template getDefiningOp<arith::ConstantIntOp>();
      if (!c || c.value() != (std::is_same_v<Before, Mul> ? 2 : 1))
        return failure();
    }
    constexpr bool mul = std::is_same_v<After, Mul>;
    auto rhs = rw.create<arith::ConstantIntOp>(op.getLoc(), mul ? 2 : 1, 8);
    rw.replaceOpWithNewOp<After>(op, op.getLhs(), rhs.getResult());
    trace += mul ? 'M' : 'S';
    return success();
  }
};

bool trial(MLIRContext &ctx, bool preferMul, bool forward, bool reverse,
           bool expectConvergence, StringRef expected) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @twice(%x: i8) -> i8 {
      %a = arith.addi %x, %x : i8
      return %a : i8
    })mlir", &ctx);
  if (!mod)
    return false;
  std::string trace;
  RewritePatternSet rules(&ctx);
  rules.add<Double<Add, Mul>>(&ctx, preferMul ? 2 : 1, trace);
  rules.add<Double<Add, Shl>>(&ctx, preferMul ? 1 : 2, trace);
  if (forward)
    rules.add<Double<Mul, Shl>>(&ctx, 1, trace);
  if (reverse)
    rules.add<Double<Shl, Mul>>(&ctx, 1, trace);
  GreedyRewriteConfig config;
  config.fold = false;
  config.cseConstants = false;
  config.enableRegionSimplification = GreedySimplifyRegionLevel::Disabled;
  config.maxNumRewrites = 4;
  config.maxIterations = 3;
  auto fn = mod->lookupSymbol<func::FuncOp>("twice");
  bool converged = succeeded(applyPatternsGreedily(fn, std::move(rules), config));
  llvm::outs() << "prefer=" << (preferMul ? "M" : "S") << " M->S=" << forward
               << " S->M=" << reverse << " trace=" << trace
               << " converged=" << converged << '\n';
  if (failed(verify(*mod)) || converged != expectConvergence)
    return false;
  if (!converged)
    return trace.size() > 2 && trace.size() <= 12 &&
           StringRef("MSMSMSMSMSMS").starts_with(trace);
  Value result = fn.front().getTerminator()->getOperand(0);
  return trace == expected &&
         (expected.back() == 'M' ? bool(result.getDefiningOp<Mul>())
                                 : bool(result.getDefiningOp<Shl>()));
}
} // namespace

int main() {
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect>();
  return !(trial(ctx, true,  false, false, true,  "M") &&
           trial(ctx, false, false, false, true,  "S") &&
           trial(ctx, true,  true,  false, true,  "MS") &&
           trial(ctx, false, true,  false, true,  "S") &&
           trial(ctx, true,  true,  true,  false, ""));
}
