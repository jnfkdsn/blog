// A teaching pass for defined scalar i32 examples. One property per solver.
// The diagnostic observer never supplies facts to the transformation.
#include "MyOps.h"
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"
#include <algorithm>

using namespace mlir;
namespace {
namespace cl = llvm::cl;
cl::opt<bool> multiples("course-multiple", cl::desc("Track divisibility by 16 instead"));
cl::opt<bool> trace("course-trace", cl::desc("Observe dynamic dependencies"));
cl::opt<bool> intra("course-intra", cl::desc("Do not follow calls"));
cl::opt<bool> rewrite("course-replace", cl::desc("Replace proven signed comparisons"));
cl::opt<bool> library99("course-library99",
    cl::desc("Assume the chapter 34 clip99 runtime contract for direct calls"));
enum Minimum { Ignore, Right, Either, Propagate };
cl::opt<Minimum> rule("course-min", cl::init(Propagate),
    cl::values(clEnumValN(Ignore, "ignore", "No rule for minsi"),
               clEnumValN(Right, "right", "Try a constant on the right"),
               clEnumValN(Either, "either", "Try a constant on either side"),
               clEnumValN(Propagate, "facts", "Read both input lattices")));

struct Fact {
  enum Kind { Empty, Yes, Any } kind = Empty;
  constexpr bool operator==(Fact b) const { return kind == b.kind; }
  static constexpr Fact join(Fact a, Fact b) { return {std::max(a.kind, b.kind)}; }
  StringRef name() const {
    if (kind == Empty) return "empty";
    if (kind == Any) return "any";
    return multiples ? "multiple" : "below";
  }
  void print(llvm::raw_ostream &os) const { os << name(); }
};
using State = dataflow::Lattice<Fact>;

constexpr Fact minimum(Fact a, Fact b) {
  if (a.kind == Fact::Empty || b.kind == Fact::Empty) return {};
  if (a.kind == Fact::Yes || b.kind == Fact::Yes) return {Fact::Yes};
  return {Fact::Any};
}

// All 36 comparable input pairs, including the unresolved arguments.
constexpr bool monotone() {
  constexpr Fact all[] = {{Fact::Empty}, {Fact::Yes}, {Fact::Any}};
  int count = 0;
  for (auto a : all) for (auto b : all)
    for (auto c : all) for (auto d : all)
      if (a.kind <= c.kind && b.kind <= d.kind) {
        ++count;
        if (minimum(a,b).kind > minimum(c,d).kind) return false;
      }
  return count == 36;
}
static_assert(monotone());

Fact transfer(Operation *op, ArrayRef<const State *> args) {
  if (auto c = dyn_cast<arith::ConstantIntOp>(op)) {
    bool ok = multiples ? c.value() % 16 == 0 : c.value() < 100;
    return {ok ? Fact::Yes : Fact::Any};
  }
  if (multiples) {
    if (!isa<arith::AddIOp, arith::MulIOp>(op)) return {Fact::Any};
    Fact a = args[0]->getValue(), b = args[1]->getValue();
    if (a.kind == Fact::Empty || b.kind == Fact::Empty) return {};
    if (isa<arith::AddIOp>(op)) return Fact::join(a, b);
    return {std::min(a.kind, b.kind)};
  }
  if (auto b = dyn_cast<my::StaticBounds>(op))
    return {b.getMaximum() < 100 ? Fact::Yes : Fact::Any};
  if (auto m = dyn_cast<arith::MinSIOp>(op)) {
    if (rule == Propagate)
      return minimum(args[0]->getValue(), args[1]->getValue());
    auto small = [](Value v) {
      auto c = v.getDefiningOp<arith::ConstantIntOp>();
      return c && c.value() < 100;
    };
    if ((rule == Right || rule == Either) && small(m.getRhs()))
      return {Fact::Yes};
    if (rule == Either && small(m.getLhs())) return {Fact::Yes};
  }
  return {Fact::Any};
}

bool watched(Operation *op) {
  return isa<arith::AndIOp, arith::CmpIOp>(op) &&
         op->getOperand(0).getType().isSignlessInteger(32);
}
StringRef functionName(Operation *op) {
  auto fn = op->getParentOfType<func::FuncOp>();
  return fn ? fn.getName() : "<module>";
}

struct Forward : dataflow::SparseForwardDataFlowAnalysis<State> {
  using SparseForwardDataFlowAnalysis::SparseForwardDataFlowAnalysis;

  void setToEntryState(State *s) override {
    propagateIfChanged(s, s->join(Fact{Fact::Any}));
  }
  void visitExternalCall(CallOpInterface call, ArrayRef<const State *>,
                         ArrayRef<State *> results) override {
    // Only under the explicit contract with conversion/library.c. A declaration
    // by itself never establishes a bound or the absence of side effects.
    // In intraprocedural mode even calls with a local body come here.
    auto direct = dyn_cast<func::CallOp>(call.getOperation());
    if (library99 && !multiples && direct && direct.getCallee() == "clip99") {
      auto callee = dyn_cast_if_present<func::FuncOp>(call.resolveCallable());
      if (callee && callee.isExternal() &&
          callee.getFunctionType() == direct.getCalleeType() &&
          direct.getNumOperands() == 1 &&
          direct.getOperand(0).getType().isSignlessInteger(32) &&
          results.size() == 1 && direct.getResult(0).getType().isSignlessInteger(32)) {
        propagateIfChanged(results.front(), results.front()->join(Fact{Fact::Yes}));
        return;
      }
    }
    setAllToEntryStates(results);
  }
  LogicalResult visitOperation(Operation *op, ArrayRef<const State *> args,
                               ArrayRef<State *> out) override {
    if (trace && watched(op))
      llvm::errs() << functionName(op) << " use " << op->getName()
                   << " lhs=" << args[0]->getValue().name() << "\n";
    if (out.size() != 1 || !op->getResult(0).getType().isSignlessInteger(32)) {
      setAllToEntryStates(out);
      return success();
    }
    Fact fact = transfer(op, args);
    propagateIfChanged(out[0], out[0]->join(fact));
    return success();
  }
};

// Observe each selected use of a value twice: at initialization, and whenever
// the solver calls the subscribed reader. The first snapshot is not updated.
struct Watch : DataFlowAnalysis {
  explicit Watch(DataFlowSolver &s) : DataFlowAnalysis(s) {}
  struct Record {
    Fact initial, last;
    unsigned visits = 0;
  };
  DenseMap<Operation *, Record> records;
  LogicalResult initialize(Operation *top) override {
    top->walk([&](Operation *op) {
      if (!watched(op)) return;
      Value x = op->getOperand(0);
      auto &r = records[op];
      r.initial = getOrCreate<State>(x)->getValue();
      r.last = getOrCreateFor<State>(getProgramPointAfter(op), x)->getValue();
    });
    return success();
  }
  LogicalResult visit(ProgramPoint *point) override {
    Operation *op = point->getPrevOp();
    auto &r = records[op];
    ++r.visits;
    r.last = getOrCreateFor<State>(point, op->getOperand(0))->getValue();
    llvm::errs() << functionName(op) << " notify " << r.visits
                 << " lhs=" << r.last.name() << "\n";
    return success();
  }
};

LogicalResult collect(ModuleOp module, SmallVectorImpl<arith::CmpIOp> &fold) {
  DataFlowConfig config;
  config.setInterprocedural(!intra);
  DataFlowSolver solver(config);
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<Forward>();
  auto *watch = trace ? solver.load<Watch>() : nullptr;
  if (failed(solver.initializeAndRun(module))) return failure();

  module.walk([&](Operation *op) {
    if (!watched(op)) return;
    auto *s = solver.lookupState<State>(op->getOperand(0));
    Fact f = s ? s->getValue() : Fact{};
    auto cmp = dyn_cast<arith::CmpIOp>(op);
    bool prove = false;
    if (!multiples && cmp && cmp.getPredicate() == arith::CmpIPredicate::slt) {
      auto k = cmp.getRhs().getDefiningOp<arith::ConstantIntOp>();
      prove = k && k.value() == 100 && f.kind == Fact::Yes;
    }
    if (prove) fold.push_back(cmp);
    auto &os = llvm::errs();
    os << functionName(op) << " final lhs=" << (s ? f.name() : "absent");
    auto *rhs = solver.lookupState<State>(op->getOperand(1));
    os << " rhs=" << (rhs ? rhs->getValue().name() : "absent");
    if (watch) {
      auto r = watch->records.lookup(op);
      os << " first=" << r.initial.name() << " last=" << r.last.name()
         << " visits=" << r.visits;
    }
    os << (prove ? " proved" : " keep") << "\n";
  });
  return success();
}

struct Solve : PassWrapper<Solve, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Solve)
  StringRef getArgument() const final { return "course-solve"; }
  void runOnOperation() final {
    SmallVector<arith::CmpIOp> fold;
    if (failed(collect(getOperation(), fold))) return signalPassFailure();
    if (!rewrite || fold.empty()) {
      markAllAnalysesPreserved();
      return;
    }
    IRRewriter rw(&getContext());
    for (auto cmp : fold) {
      rw.setInsertionPoint(cmp);
      rw.replaceOpWithNewOp<arith::ConstantIntOp>(cmp, 1, 1);
    }
  }
};
} // namespace

void registerQueries(DialectRegistry &);
void registerFlow(DialectRegistry &registry) {
  registerQueries(registry);
  PassRegistration<Solve>();
}
