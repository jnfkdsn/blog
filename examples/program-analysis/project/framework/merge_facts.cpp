// MLIR 20.1.8, for the supplied total i32 programs only. No poison,
// undefined operands, arithmetic flags or casts with extra preconditions.
#include <algorithm>
#include <optional>
#include "mlir/Analysis/DataFlow/ConstantPropagationAnalysis.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
namespace {
struct Fact {
  unsigned residues = 0; // possible low bits: 1 for even, 2 for odd
  unsigned bound = 0;    // 0 waiting, 1 signed value < 100, 2 unknown
  bool operator==(Fact b) const {
    return residues == b.residues && bound == b.bound;
  }
  static Fact join(Fact a, Fact b) {
    return {a.residues | b.residues, std::max(a.bound,b.bound)};
  }
  void print(llvm::raw_ostream &os) const {
    os << "residues=" << residues << " bound=" << bound;
  }
};
using State = dataflow::Lattice<Fact>;

std::optional<int64_t> literal(Value x) {
  if (auto c = x.getDefiningOp<arith::ConstantIntOp>()) return c.value();
  return std::nullopt;
}

unsigned add(unsigned a, unsigned b) {
  unsigned out = 0;
  for (int x = 0; x != 2; ++x)
    for (int y = 0; y != 2; ++y)
      if ((a & (1u << x)) && (b & (1u << y)))
        out |= 1u << (x ^ y);
  return out;
}

class Analysis : public dataflow::SparseForwardDataFlowAnalysis<State> {
  unsigned mode;
public:
  Analysis(DataFlowSolver &solver, unsigned mode)
      : SparseForwardDataFlowAnalysis(solver), mode(mode) {}
  void setToEntryState(State *s) override {
    propagateIfChanged(s, s->join(Fact{3,2}));
  }
  LogicalResult visitOperation(Operation *op, ArrayRef<const State *> args,
                               ArrayRef<State *> results) override {
    if (results.size()!=1 || !op->getResult(0).getType().isInteger(32)) {
      setAllToEntryStates(results);
      return success();
    }
    Fact out{3,2};
    if (auto c = literal(op->getResult(0))) {
      out = {1u << (*c & 1), *c<100 ? 1u : 2u};
    } else if (isa<arith::AddIOp>(op)) {
      out.residues = add(args[0]->getValue().residues,
                         args[1]->getValue().residues);
    } else if (auto m = dyn_cast<arith::MinSIOp>(op)) {
      auto below = [](Value v) {
        auto c = literal(v);
        return c && *c<100;
      };
      if (mode==3) {
        auto a=args[0]->getValue().bound, b=args[1]->getValue().bound;
        out.bound = (!a || !b) ? 0 : std::min(a,b);
      } else if ((mode>=1 && below(m.getRhs())) ||
                 (mode>=2 && below(m.getLhs()))) {
        out.bound=1;
      }
    }
    propagateIfChanged(results[0],results[0]->join(out));
    return success();
  }
};

using Plan = SmallVector<std::pair<Operation *, int>>;
LogicalResult plan(ModuleOp module, unsigned mode, Plan &edits) {
  DataFlowSolver solver;
  solver.load<dataflow::DeadCodeAnalysis>();
  solver.load<dataflow::SparseConstantPropagation>();
  solver.load<Analysis>(mode);
  if (failed(solver.initializeAndRun(module))) return failure();
  module.walk([&](Operation *op) {
    bool bit = isa<arith::AndIOp>(op);
    auto cmp = dyn_cast<arith::CmpIOp>(op);
    if (!bit && (!cmp || cmp.getPredicate()!=arith::CmpIPredicate::slt)) return;
    Value x = op->getOperand(0);
    if (!x.getType().isInteger(32) || literal(op->getOperand(1))!=(bit?1:100))
      return;
    auto *s = solver.lookupState<State>(x);
    Fact f = s ? s->getValue() : Fact{};
    int result = -1;
    if (bit && (f.residues==1 || f.residues==2)) result=f.residues-1;
    if (!bit && f.bound==1) result=1;
    llvm::errs() << op->getParentOfType<func::FuncOp>().getName() << " ";
    f.print(llvm::errs());
    llvm::errs() << " -> " << (result<0?"keep":result?"one":"zero") << "\n";
    if (result>=0) edits.emplace_back(op,result);
  });
  return success();
}
} // namespace

int main(int argc,char **argv) {
  if (argc!=3 || llvm::StringRef(argv[1]).size()!=1 ||
      *argv[1]<'0' || *argv[1]>'3') return 2;
  MLIRContext ctx;
  ctx.loadDialect<arith::ArithDialect,cf::ControlFlowDialect,
                  func::FuncDialect,scf::SCFDialect>();
  auto m = parseSourceFile<ModuleOp>(argv[2],&ctx);
  if (!m || failed(verify(*m))) return 1;
  Plan edits;
  if (failed(plan(*m,*argv[1]-'0',edits))) return 1;
  IRRewriter rw(&ctx);
  for (auto [op,value] : edits) {
    rw.setInsertionPoint(op);
    unsigned width = op->getResult(0).getType().getIntOrFloatBitWidth();
    rw.replaceOpWithNewOp<arith::ConstantIntOp>(op,value,width);
  }
  if (failed(verify(*m))) return 1;
  m->print(llvm::outs());
  llvm::outs() << "\n";
}
