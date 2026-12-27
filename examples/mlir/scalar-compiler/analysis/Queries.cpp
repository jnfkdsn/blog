#include "MyOps.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {
// Probe the diamond in availability.mlir, including one deliberate edit.
// IR references are still valid; the old live sets are a snapshot.
struct Availability : PassWrapper<Availability, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Availability)
  StringRef getArgument() const final { return "course-availability"; }
  void runOnOperation() final {
    auto fn = getOperation().lookupSymbol<func::FuncOp>("choose");
    if (!fn || std::distance(fn.begin(), fn.end()) != 4)
      return signalPassFailure();
    Block *entry = &fn.front(), *left = entry->getNextNode();
    Block *right = left->getNextNode(), *join = right->getNextNode();
    auto add = dyn_cast<arith::AddIOp>(left->front());
    auto sum = dyn_cast<arith::AddIOp>(join->front());
    if (!add || !sum || join->getNumArguments() != 1 ||
        sum.getLhs() != join->getArgument(0))
      return signalPassFailure();

    DominanceInfo dom(fn);
    Value x = sum.getRhs(), arg = sum.getLhs(), local = add.getResult();
    auto &os = llvm::errs();
    os << "dominates x@sum=" << dom.dominates(x, sum)
       << " left@branch=" << dom.dominates(local, left->getTerminator())
       << " left@sum=" << dom.dominates(local, sum)
       << " argument@sum=" << dom.dominates(arg, sum)
       << " sum@sum=" << dom.dominates(sum.getResult(), sum)
       << " strict=" << dom.properlyDominates(sum.getResult(), sum) << "\n";
    Liveness before(fn);
    auto show = [&](StringRef tag, const Liveness &live) {
      os << tag << " x.in(left,right,join)=" << live.getLiveIn(left).count(x)
         << live.getLiveIn(right).count(x) << live.getLiveIn(join).count(x)
         << " x.out(left)=" << live.getLiveOut(left).count(x)
         << " left.out(left)=" << live.getLiveOut(left).count(local)
         << " argument.in(join)=" << live.getLiveIn(join).count(arg) << "\n";
    };
    show("original", before);
    IRRewriter rw(&getContext());
    rw.modifyOpInPlace(sum, [&] { sum.getRhsMutable().set(arg); });
    show("snapshot", before);
    show("rebuilt", Liveness(fn));
  }
};

// straight-line pairs: first load, one intervening operation, second load.
struct Memory : PassWrapper<Memory, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Memory)
  StringRef getArgument() const final { return "course-memory"; }
  void runOnOperation() final {
    AliasAnalysis aa(getOperation());
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      if (fn.isExternal()) continue;
      SmallVector<memref::LoadOp> reads;
      for (auto read : fn.front().getOps<memref::LoadOp>()) reads.push_back(read);
      if (reads.size() != 2) continue;
      Operation *middle = reads[0]->getNextNode();
      if (!middle || middle->getNextNode() != reads[1]) continue;
      Value p = reads[0].getMemRef();
      auto &os = llvm::errs();
      os << fn.getName() << " reads=" << aa.alias(p, reads[1].getMemRef());
      if (auto store = dyn_cast<memref::StoreOp>(middle))
        os << " target=" << aa.alias(p, store.getMemRef());
      os << " middle=" << aa.getModRef(middle, p) << "\n";
    }
    markAllAnalysesPreserved();
  }
};
// Change the specification of the fixture, not an optimization.
struct Edit : PassWrapper<Edit, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Edit)
  StringRef getArgument() const final { return "course-edit"; }
  void runOnOperation() final {
    auto fn = getOperation().lookupSymbol<func::FuncOp>("edit");
    if (!fn) return signalPassFailure();
    IRRewriter rw(&getContext());
    fn.walk([&](my::ClampOp op) {
      if (op.getUpperAttr().getInt() != 99) return;
      rw.modifyOpInPlace(op, [&] {
        op.setUpperAttr(rw.getI32IntegerAttr(100));
      });
      llvm::errs() << "edit upper 99 -> 100\n";
    });
  }
};
} // namespace

void registerQueries(DialectRegistry &registry) {
  registry.insert<memref::MemRefDialect>();
  PassRegistration<Availability>();
  PassRegistration<Memory>();
  PassRegistration<Edit>();
}
