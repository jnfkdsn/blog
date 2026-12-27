#include "MyOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"
using namespace mlir;

namespace {
// The wrong model is a deliberate counterexample, enabled only by request.
enum Model { Off, Exact, Wrong };
llvm::cl::opt<Model> model("my-model", llvm::cl::init(Off),
  llvm::cl::values(clEnumValN(Off, "off", "No external model"),
                   clEnumValN(Exact, "exact", "Inclusive bounds"),
                   clEnumValN(Wrong, "wrong", "Pretend the upper end is excluded")));
struct Bounds : my::StaticBounds::ExternalModel<Bounds, my::OpaqueClampOp> {
  int64_t getMinimum(Operation *op) const {
    return cast<my::OpaqueClampOp>(op).getLowerAttr().getInt();
  }
  int64_t getMaximum(Operation *op) const {
    int64_t hi = cast<my::OpaqueClampOp>(op).getUpperAttr().getInt();
    return model == Wrong && hi > getMinimum(op) ? hi - 1 : hi;
  }
};

void edges(RegionBranchOpInterface op) {
  auto list = [&](RegionBranchPoint from, StringRef name) {
    SmallVector<RegionSuccessor> next;
    op.getSuccessorRegions(from, next);
    for (auto to : next) {
      auto values = from.isParent()
          ? op.getEntrySuccessorOperands(to)
          : cast<RegionBranchTerminatorOpInterface>(
                from.getRegionOrNull()->front().getTerminator()).getSuccessorOperands(to);
      llvm::errs() << name << " -> " << (to.isParent() ? "parent" : "body")
                   << " send=" << values.size()
                   << " receive=" << to.getSuccessorInputs().size() << "\n";
    }
  };
  list(RegionBranchPoint::parent(), "parent");
  list(op->getRegion(0), "body");
}

struct Report : PassWrapper<Report, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Report)
  StringRef getArgument() const final { return "my-report"; }
  void runOnOperation() final {
    getOperation().walk([](Operation *op) {
      if (op->getName().getDialectNamespace() != "my") return;
      llvm::errs() << op->getName() << " no-memory=" << isMemoryEffectFree(op)
                   << " speculate=" << isSpeculatable(op)
                   << " dead=" << isOpTriviallyDead(op);
      if (auto b = dyn_cast<my::StaticBounds>(op))
        llvm::errs() << " bounds=[" << b.getMinimum() << "," << b.getMaximum() << "]";
      else
        llvm::errs() << " bounds=unknown";
      llvm::errs() << "\n";
      if (isa<my::ScopeOp>(op)) edges(cast<RegionBranchOpInterface>(op));
    });
    markAllAnalysesPreserved();
  }
};

// Rewrite only signed comparisons whose right side is an i32 constant.
struct Prove : PassWrapper<Prove, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Prove)
  StringRef getArgument() const final { return "my-use-bound"; }
  void runOnOperation() final {
    IRRewriter rw(&getContext());
    getOperation().walk([&](arith::CmpIOp cmp) {
      if (cmp.getPredicate() != arith::CmpIPredicate::slt ||
          !cmp.getLhs().getType().isSignlessInteger(32)) return;
      auto def = cmp.getLhs().getDefiningOp();
      auto rhs = cmp.getRhs().getDefiningOp<arith::ConstantIntOp>();
      auto b = dyn_cast_or_null<my::StaticBounds>(def);
      if (!rhs || !b || b.getMaximum() >= rhs.value()) return;
      rw.setInsertionPoint(cmp);
      rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 1, 1);
    });
  }
};

struct Shapes : PassWrapper<Shapes, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Shapes)
  StringRef getArgument() const final { return "my-shapes"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<tensor::TensorDialect, arith::ArithDialect>();
  }
  void runOnOperation() final {
    SmallVector<my::AddOneOp> work;
    getOperation().walk([&](my::AddOneOp add) { work.push_back(add); });
    for (auto add : work) {
      OpBuilder b(add);
      OperationState state(add.getLoc(), my::AddOneOp::getOperationName());
      my::AddOneOp::build(b, state, add.getInput());
      llvm::errs() << "inferred " << state.types.front() << " dims";
      ReifiedRankedShapedTypeDims shapes;
      auto iface = cast<ReifyRankedShapedTypeOpInterface>(add.getOperation());
      if (failed(iface.reifyResultShapes(b, shapes))) return signalPassFailure();
      for (OpFoldResult dim : shapes.front())
        if (auto attr = dyn_cast<Attribute>(dim))
          llvm::errs() << " " << cast<IntegerAttr>(attr).getInt();
        else
          llvm::errs() << " " << cast<Value>(dim).getDefiningOp()->getName();
      // Only forward known, in-range dimension queries on this one result.
      IRRewriter rw(&getContext());
      for (Operation *user : llvm::make_early_inc_range(add->getUsers())) {
        auto query = dyn_cast<tensor::DimOp>(user);
        if (!query) continue;
        auto index = query.getConstantIndex();
        if (!index || *index < 0 || *index >= 2) continue;
        OpFoldResult dim = shapes.front()[*index];
        rw.setInsertionPoint(query);
        if (auto v = dyn_cast<Value>(dim))
          rw.replaceOp(query, v);
        else
          rw.replaceOpWithNewOp<arith::ConstantIndexOp>(
              query, cast<IntegerAttr>(cast<Attribute>(dim)).getInt());
      }
      llvm::errs() << "\n";
    }
  }
};

// Execute the scalar subset. This is deliberately not a general conversion.
void expandScope(IRRewriter &rw, my::ScopeOp scope) {
  auto loc = scope.getLoc();
  Value cond = scope.getGuard();
  if (!cond) cond = rw.create<arith::ConstantIntOp>(loc, 1, 1);
  auto branch = rw.create<scf::IfOp>(loc, scope->getResultTypes(), cond, true);
  auto yield = cast<my::YieldOp>(scope.getBody().front().back());
  Block *thenBlock = branch.thenBlock();
  rw.inlineBlockBefore(&scope.getBody().front(), thenBlock, thenBlock->end(),
                       ValueRange{scope.getInput()});
  rw.setInsertionPoint(yield);
  rw.replaceOpWithNewOp<scf::YieldOp>(yield, yield.getValue());
  rw.setInsertionPointToEnd(branch.elseBlock());
  rw.create<scf::YieldOp>(loc, scope.getInput());
  rw.replaceOp(scope, branch.getResults());
}

struct Expand : PassWrapper<Expand, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Expand)
  StringRef getArgument() const final { return "my-expand"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect, scf::SCFDialect>();
  }
  void runOnOperation() final {
    IRRewriter rw(&getContext());
    getOperation().walk<WalkOrder::PostOrder>([&](Operation *op) {
      rw.setInsertionPoint(op);
      if (auto add = dyn_cast<my::AddOp>(op)) {
        rw.replaceOpWithNewOp<arith::AddIOp>(op, add.getLhs(), add.getRhs());
      } else if (auto group = dyn_cast<my::GroupSumOp>(op)) {
        auto loc = op->getLoc();
        SmallVector<Value> sums;
        for (auto values : group.getGroups()) {
          Value sum = rw.create<arith::ConstantIntOp>(loc, 0, 32);
          for (Value v : values) sum = rw.create<arith::AddIOp>(loc, sum, v);
          sums.push_back(sum);
        }
        rw.replaceOp(op, sums);
      } else if (auto scope = dyn_cast<my::ScopeOp>(op)) {
        expandScope(rw, scope);
      } else if (isa<my::ClampOp, my::OpaqueClampOp>(op)) {
        auto bound = [&](StringRef key) {
          auto v = op->getAttrOfType<IntegerAttr>(key).getInt();
          return rw.create<arith::ConstantIntOp>(op->getLoc(), v, 32);
        };
        auto lo = bound("lower"), hi = bound("upper");
        auto tmp = rw.create<arith::MaxSIOp>(op->getLoc(), op->getOperand(0), lo);
        rw.replaceOpWithNewOp<arith::MinSIOp>(op, tmp, hi);
      }
    });
  }
};
} // namespace

void registerPatterns();
void registerMy(DialectRegistry &registry) {
  registry.insert<my::MyDialect, tensor::TensorDialect>();
  registry.addExtension(+[](MLIRContext *ctx, my::MyDialect *) {
    if (model != Off) my::OpaqueClampOp::attachInterface<Bounds>(*ctx);
  });
  PassRegistration<Report>();
  PassRegistration<Prove>();
  PassRegistration<Shapes>();
  PassRegistration<Expand>();
  registerPatterns();
}
