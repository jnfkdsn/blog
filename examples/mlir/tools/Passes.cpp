#include "Advance.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using my::AdvanceOp;

namespace {
// A typed walk would call classof before we can reject an unregistered namesake.
bool isStaticAdvance(Operation *op) {
  return op && op->getName().getStringRef() == "my.advance" &&
         op->getName().getTypeID() == TypeID::get<AdvanceOp>();
}

APInt displacement(AdvanceOp op) {
  APInt amount = op.getCountAttr().getValue();
  if (auto step = op.getStepAttr())
    amount *= step.getValue();
  return amount;
}

template <bool Fault>
struct Combine : PassWrapper<Combine<Fault>, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Combine)
  StringRef getArgument() const final {
    return Fault ? "my-mix" : "my-combine";
  }
  StringRef getDescription() const final { return "Combine adjacent advances"; }

  void runOnOperation() override {
    OpBuilder b(this->getOperation());
    this->getOperation().walk([&](Operation *op) {
      if (!isStaticAdvance(op))
        return;
      auto outer = cast<AdvanceOp>(op);
      Operation *producer = outer.getBase().getDefiningOp();
      if (!isStaticAdvance(producer))
        return;
      auto inner = cast<AdvanceOp>(producer);
      APInt count = Fault ? inner.getCountAttr().getValue() +
                                outer.getCountAttr().getValue()
                          : displacement(inner) + displacement(outer);
      // Change only this use. A different consumer may still need inner.
      outer->setOperand(0, inner.getBase());
      outer->setAttr("count", b.getIntegerAttr(b.getI32Type(), count));
      if (!Fault && MY_SCHEMA == 2)
        outer->setAttr("step", b.getI32IntegerAttr(1));
    });
  }
};

struct Expand : PassWrapper<Expand, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Expand)
  StringRef getArgument() const final { return "my-expand"; }
  StringRef getDescription() const final { return "Lower static advances to i32 adds"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect>();
  }
  void runOnOperation() override {
    SmallVector<AdvanceOp> work;
    WalkResult status = getOperation().walk([&](Operation *op) {
      if (op->getName().getStringRef() != "my.advance")
        return WalkResult::advance();
      if (!isStaticAdvance(op)) {
        op->emitError("my-expand requires the static my.advance definition");
        return WalkResult::interrupt();
      }
      work.push_back(cast<AdvanceOp>(op));
      return WalkResult::advance();
    });
    if (status.wasInterrupted())
      return signalPassFailure();
    for (auto op : work) {
      OpBuilder b(op);
      auto c = b.create<arith::ConstantOp>(
          op.getLoc(), b.getIntegerAttr(b.getI32Type(), displacement(op)));
      auto sum = b.create<arith::AddIOp>(op.getLoc(), op.getBase(), c);
      op.getResult().replaceAllUsesWith(sum.getResult());
      op.erase();
    }
  }
};
} // namespace

void registerAdvancePasses() {
  PassRegistration<Combine<true>>();
  PassRegistration<Combine<false>>();
  PassRegistration<Expand>();
}
