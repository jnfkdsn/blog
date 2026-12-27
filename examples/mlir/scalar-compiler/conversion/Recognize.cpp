// A narrow inverse of the two assignment trees emitted by chapter 8.
// Match only exact arms. In particular, never discard an extra call.
#include "MyOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;
namespace {
struct Arm {
  Value x;
  int64_t bound;
};
std::optional<Arm> update(scf::IfOp op, arith::CmpIPredicate pred) {
  if (!op || op.getNumResults() != 1 ||
      !op.getResult(0).getType().isSignlessInteger(32)) return {};
  auto cmp = op.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != pred) return {};
  auto k = cmp.getRhs().getDefiningOp<arith::ConstantIntOp>();
  if (!k || !k.getType().isSignlessInteger(32)) return {};

  // The source generator emits a literal in the true arm, nothing else.
  Block *yes = op.thenBlock(), *no = op.elseBlock();
  if (std::distance(yes->begin(), yes->end()) != 2 ||
      std::distance(no->begin(), no->end()) != 1) return {};
  auto literal = dyn_cast<arith::ConstantIntOp>(yes->front());
  if (!literal || literal.getValue() != k.getValue()) return {};
  if (op.thenYield().getOperand(0) != literal.getResult() ||
      op.elseYield().getOperand(0) != cmp.getLhs()) return {};
  return Arm{cmp.getLhs(), k.value()};
}

struct Recognize : PassWrapper<Recognize, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Recognize)
  StringRef getArgument() const final { return "course-recognize"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<my::MyDialect>();
  }
  void runOnOperation() final {
    IRRewriter rw(&getContext());
    getOperation().walk([&](scf::IfOp upper) {
      auto hi = update(upper, arith::CmpIPredicate::sgt);
      if (!hi) return;
      auto lower = hi->x.getDefiningOp<scf::IfOp>();
      auto lo = update(lower, arith::CmpIPredicate::slt);
      if (!lo || lo->bound > hi->bound) return;
      rw.setInsertionPoint(upper);
      rw.replaceOpWithNewOp<my::ClampOp>(upper, lo->x,
          rw.getI32IntegerAttr(lo->bound), rw.getI32IntegerAttr(hi->bound));
      // The lower operation or either comparison may have other users.
      // Let normal dead-code elimination decide which definitions to erase.
    });
  }
};
} // namespace
void registerRecognize() { PassRegistration<Recognize>(); }
