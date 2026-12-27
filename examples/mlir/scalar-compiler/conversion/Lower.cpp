// LLVM/MLIR 20.1.8. Narrow examples for chapters 27–33. This pass changes
// representations. It does not decide equivalence or implement the host ABI.
#include "MyOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/CommandLine.h"
using namespace mlir;

namespace {
namespace cl = llvm::cl;
enum Mode { Full, Partial, Analyze, Recursive };
cl::opt<Mode> mode("course-mode", cl::init(Full),
  cl::values(clEnumValN(Full, "full", "Convert the whole module"),
             clEnumValN(Partial, "partial", "Permit unknown original operations"),
             clEnumValN(Analyze, "analysis", "Report legalizable original ops"),
             clEnumValN(Recursive, "recursive", "Leave legal functions opaque")));
enum Route { Direct, Staged, Try, Blocked };
cl::opt<Route> route("course-path", cl::init(Direct),
  cl::values(clEnumValN(Direct, "direct", "Lower limit directly"),
             clEnumValN(Staged, "staged", "Lower limit through clamp"),
             clEnumValN(Try, "try", "Attempt an unusable alternative first"),
             clEnumValN(Blocked, "blocked", "Only the unusable alternative")));
enum Omit { Nothing, Clamp, Call, Return, Branch, Region, Select };
cl::opt<Omit> omit("course-disable", cl::init(Nothing),
  cl::values(clEnumValN(Clamp, "clamp", "Omit the clamp pattern"),
             clEnumValN(Call, "call", "Omit calls"),
             clEnumValN(Return, "return", "Omit returns"),
             clEnumValN(Branch, "branch", "Omit cf.br"),
             clEnumValN(Region, "region", "Omit SCF rewrites"),
             clEnumValN(Select, "select", "Omit the range select pattern")));
cl::opt<bool> openSelect("course-open-select", cl::desc("Accept any arith.select"));
enum Boundary { Closed, OldUser, OldDef };
cl::opt<Boundary> hold("course-hold", cl::init(Closed),
  cl::values(clEnumValN(OldUser, "user", "Leave as_int unchanged"),
             clEnumValN(OldDef, "def", "Leave limit unchanged")));
enum Bridge { Build, Missing, Defer };
cl::opt<Bridge> bridge("course-bridge", cl::init(Build),
  cl::values(clEnumValN(Build, "build", "Build range boundaries"),
             clEnumValN(Missing, "missing", "Omit materializers"),
             clEnumValN(Defer, "defer", "Keep unrealized casts")));
cl::opt<bool> wrong("course-swap-pair", cl::desc("Deliberate counterexample: reverse each pack"));
cl::opt<bool> logSteps("course-steps", cl::desc("Log tentative rewrites, not commits"));

struct LowerTypes : TypeConverter {
  LowerTypes() {
    addConversion([](Type t) { return t; });
    addConversion([](my::RangeType t) -> Type {
      return IntegerType::get(t.getContext(), 32);
    });
    addConversion([](TupleType t, SmallVectorImpl<Type> &out) -> LogicalResult {
      if (t.size() == 0) return success(); // unit, no data
      if (t.size() != 2 || !t.getType(0).isSignlessInteger(32) ||
          !t.getType(1).isSignlessInteger(32)) return failure();
      llvm::append_range(out, t.getTypes());
      return success();
    });
    if (bridge != Build) return;
    // Only for a converted value that already represents a valid range value.
    addSourceMaterialization([](OpBuilder &b, my::RangeType t,
                                ValueRange args, Location loc) -> Value {
      if (args.size() != 1 || !args[0].getType().isSignlessInteger(32)) return {};
      if (logSteps) llvm::errs() << "source i32 -> " << t << "\n";
      auto bounds = my::BoundsAttr::get(b.getContext(), t.getLower(), t.getUpper());
      return b.create<my::LimitOp>(loc, t, args[0], bounds);
    });
    addTargetMaterialization([](OpBuilder &b, IntegerType t,
                                ValueRange args, Location loc) -> Value {
      if (!t.isSignlessInteger(32) || args.size() != 1 ||
          !isa<my::RangeType>(args[0].getType())) return {};
      if (logSteps) llvm::errs() << "target " << args[0].getType() << " -> i32\n";
      return b.create<my::AsIntOp>(loc, args[0]);
    });
  }
};

Value clip(ConversionPatternRewriter &rw, Location loc, Value x, int64_t l, int64_t h) {
  auto lo = rw.create<arith::ConstantIntOp>(loc, l, 32);
  auto hi = rw.create<arith::ConstantIntOp>(loc, h, 32);
  Value boundedBelow = rw.create<arith::MaxSIOp>(loc, x, lo);
  return rw.create<arith::MinSIOp>(loc, boundedBelow, hi);
}

struct LowerClamp : OpConversionPattern<my::ClampOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::ClampOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    if (logSteps) llvm::errs() << "try clamp -> arith\n";
    rw.replaceOp(op, clip(rw, op.getLoc(), a.getInput(), op.getMinimum(), op.getMaximum()));
    return success();
  }
};

// Two alternative routes. The first is a valid local expansion with no
// registered lowering for its result. Its log is deliberately external to IR.
struct Trial : OpConversionPattern<my::LimitOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::LimitOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<my::OpaqueClampOp>(op, a.getInput(),
        rw.getI32IntegerAttr(op.getMinimum()), rw.getI32IntegerAttr(op.getMaximum()));
    if (logSteps) llvm::errs() << "try limit -> opaque_clamp\n";
    return success();
  }
};

struct LowerLimit : OpConversionPattern<my::LimitOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::LimitOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    int64_t l = op.getMinimum(), h = op.getMaximum();
    if (route == Staged) {
      if (logSteps) llvm::errs() << "try limit -> clamp\n";
      rw.replaceOpWithNewOp<my::ClampOp>(op, a.getInput(),
          rw.getI32IntegerAttr(l), rw.getI32IntegerAttr(h));
    } else {
      if (logSteps) llvm::errs() << "try limit -> arith\n";
      rw.replaceOp(op, clip(rw, op.getLoc(), a.getInput(), l, h));
    }
    return success();
  }
};

struct Read : OpConversionPattern<my::AsIntOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::AsIntOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    if (logSteps)
      llvm::errs() << "read original=" << op.getInput().getType()
                   << " adaptor=" << a.getInput().getType() << "\n";
    rw.replaceOp(op, a.getInput());
    return success();
  }
};

struct LowerScope : OpConversionPattern<my::ScopeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::ScopeOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    Value test = a.getGuard();
    auto loc = op.getLoc();
    if (!test) test = rw.create<arith::ConstantIntOp>(loc, 1, 1);
    auto branch = rw.create<scf::IfOp>(loc, op->getResultTypes(), test, true);
    Block *dest = branch.thenBlock();
    rw.inlineBlockBefore(&op.getBody().front(), dest, dest->end(), a.getInput());
    rw.setInsertionPointToEnd(branch.elseBlock());
    rw.create<scf::YieldOp>(loc, a.getInput());
    rw.replaceOp(op, branch.getResults());
    return success();
  }
};
struct LowerYield : OpConversionPattern<my::YieldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::YieldOp op, OpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    if (!isa<scf::IfOp>(op->getParentOp())) return failure();
    rw.replaceOpWithNewOp<scf::YieldOp>(op, a.getValue());
    return success();
  }
};

// Canonicalization can turn a range-valued scf.if into an arith.select.
// The integer dialect name alone does not ensure integer data.
struct RangeSelect : OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(arith::SelectOp op, OneToNOpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    if (!isa<my::RangeType>(op.getType()) || !op->getAttrs().empty())
      return failure();
    rw.replaceOpWithNewOp<arith::SelectOp>(op, a.getCondition().front(),
        a.getTrueValue().front(), a.getFalseValue().front());
    return success();
  }
};

struct Split : OpConversionPattern<my::PackOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(my::PackOp op, OneToNOpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    Value left = a.getFirst().front(), right = a.getSecond().front();
    if (wrong) std::swap(left, right);
    SmallVector<Value> pair{left, right};
    rw.replaceOpWithMultiple(op, {ValueRange(pair)});
    return success();
  }
};

template <typename T, unsigned slot>
struct Project : OpConversionPattern<T> {
  using OpConversionPattern<T>::OpConversionPattern;
  LogicalResult matchAndRewrite(T op, typename OpConversionPattern<T>::OneToNOpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    ValueRange values = a.getInput();
    if (values.size() != 2) return failure();
    rw.replaceOp(op, values[slot]);
    return success();
  }
};
struct Jump : OpConversionPattern<cf::BranchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(cf::BranchOp op, OneToNOpAdaptor a,
                               ConversionPatternRewriter &rw) const override {
    SmallVector<Value> flat;
    for (ValueRange part : a.getOperands()) llvm::append_range(flat, part);
    rw.replaceOpWithNewOp<cf::BranchOp>(op, op.getDest(), flat);
    return success();
  }
};

struct Signatures : PassWrapper<Signatures, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Signatures)
  StringRef getArgument() const final { return "course-signatures"; }
  void runOnOperation() final {
    LowerTypes types;
    // Adding an unconditional identity last shadows the earlier rules.
    TypeConverter shadow(types);
    shadow.addConversion([](Type t) { return t; });
    auto &os = llvm::errs();
    for (auto fn : getOperation().getOps<func::FuncOp>()) {
      auto inputs = fn.getFunctionType().getInputs();
      TypeConverter::SignatureConversion sig(inputs.size());
      os << fn.getName() << " ";
      if (failed(types.convertSignatureArgs(inputs, sig))) {
        os << "rejected, identity-last legal="
           << shadow.isLegal(inputs) << "\n";
        continue;
      }
      os << "new-arity=" << sig.getConvertedTypes().size()
         << " identity-last legal=" << shadow.isLegal(inputs) << "\n";
      for (unsigned i = 0; i < inputs.size(); ++i) {
        os << "  " << i << " " << inputs[i] << " -> ";
        if (auto m = sig.getInputMapping(i))
          os << "[" << m->inputNo << "," << m->inputNo + m->size << ")";
        else os << "dropped";
        os << "\n";
      }
    }
    markAllAnalysesPreserved();
  }
};

// The attempts above log directly, this observer only uses the name allowed
// by the 20.1.8 delayed-notification contract.
struct Insertions : RewriterBase::Listener {
  void notifyOperationInserted(Operation *op, OpBuilder::InsertPoint) override {
    llvm::errs() << "insert " << op->getName() << "\n";
  }
};

struct Convert : PassWrapper<Convert, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Convert)
  StringRef getArgument() const final { return "course-convert"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<my::MyDialect, arith::ArithDialect, scf::SCFDialect>();
  }
  void runOnOperation() final {
    auto *ctx = &getContext();
    auto module = getOperation();
    LowerTypes types;
    ConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    target.addLegalDialect<arith::ArithDialect>();
    if (!openSelect)
      target.addDynamicallyLegalOp<arith::SelectOp>(
          [&](arith::SelectOp op) { return types.isLegal(op.getOperation()); });
    // opaque_clamp is deliberately unspecified on the ordinary routes.
    target.addIllegalOp<my::ClampOp, my::ScopeOp, my::YieldOp, my::PackOp,
                        my::FirstOp, my::SecondOp>();
    if (route == Try || route == Blocked) target.addIllegalOp<my::OpaqueClampOp>();
    if (hold == OldDef) target.addLegalOp<my::LimitOp>();
    else target.addIllegalOp<my::LimitOp>();
    if (hold == OldUser) target.addLegalOp<my::AsIntOp>();
    else target.addIllegalOp<my::AsIntOp>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp fn) {
      return types.isSignatureLegal(fn.getFunctionType()) && types.isLegal(&fn.getBody());
    });
    if (mode == Recursive) target.markOpRecursivelyLegal<func::FuncOp>();
    target.addDynamicallyLegalOp<func::CallOp, func::ReturnOp, cf::BranchOp,
                                 cf::CondBranchOp>([&](Operation *op) {
      return types.isLegal(op);
    });

    RewritePatternSet patterns(ctx);
    patterns.add<Read, LowerScope, LowerYield, Split, Project<my::FirstOp,0>,
                 Project<my::SecondOp,1>>(types, ctx);
    if (omit != Select) patterns.add<RangeSelect>(types, ctx);
    if (omit != Clamp) patterns.add<LowerClamp>(types, ctx);
    if (route == Try || route == Blocked) patterns.add<Trial>(types, ctx, PatternBenefit(2));
    if (route != Blocked) patterns.add<LowerLimit>(types, ctx, PatternBenefit(1));
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, types);
    if (omit != Call) populateCallOpTypeConversionPattern(patterns, types);
    if (omit != Return) populateReturnOpTypeConversionPattern(patterns, types);
    if (omit != Branch) patterns.add<Jump>(types, ctx);
    scf::populateSCFStructuralTypeConversionTarget(types, target);
    if (omit != Region) scf::populateSCFStructuralTypeConversions(types, patterns);

    Insertions listener;
    ConversionConfig config;
    if (logSteps) config.listener = &listener;
    config.buildMaterializations = bridge != Defer;
    DenseSet<Operation *> report;
    if (mode == Analyze) {
      config.legalizableOps = &report;
      if (failed(applyAnalysisConversion(module, target, std::move(patterns), config)))
        return signalPassFailure();
      module.walk([&](Operation *op) {
        llvm::errs() << "analysis " << op->getName()
                     << (report.contains(op) ? " yes\n" : " no\n");
      });
    } else if (mode == Partial) {
      config.unlegalizedOps = &report;
      if (failed(applyPartialConversion(module, target, std::move(patterns), config)))
        return signalPassFailure();
      module.walk([&](Operation *op) {
        if (report.contains(op)) llvm::errs() << "kept " << op->getName() << "\n";
      });
    } else if (failed(applyFullConversion(module, target, std::move(patterns), config))) {
      return signalPassFailure();
    }
  }
};
} // namespace
void registerRecognize();
void registerConversionLessons() {
  registerRecognize();
  PassRegistration<Signatures>();
  PassRegistration<Convert>();
}
