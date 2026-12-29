#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

using namespace mlir;
using Fn = func::FuncOp;

// Count *return positions* of the first argument H. Internal uses are separate.
static int countH(Fn f) {
  auto *ret = f.front().getTerminator();
  return llvm::count(ret->getOperands(), f.getArgument(0));
}
static int constructed = 0;
struct Demand {
  int slots;
  explicit Demand(Fn f) : slots(countH(f)) { ++constructed; }
};

struct Observe : PassWrapper<Observe, OperationPass<Fn>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Observe)
  void runOnOperation() final {
    if (getOperation().isExternal()) return;
    auto &fact = getAnalysis<Demand>();
    llvm::outs() << "  cached=" << fact.slots << " actual=" << countH(getOperation())
                 << " constructions=" << constructed << "\n";
    markAllAnalysesPreserved();
  }
};

struct Change : PassWrapper<Change, OperationPass<Fn>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Change)
  explicit Change(bool lie = false) : stale(lie) {}
  bool stale;
  void runOnOperation() final {
    Fn f = getOperation();
    if (f.isExternal()) return;
    auto *ret = f.front().getTerminator();
    ret->setOperand(1, f.getArgument(0));   // (R,P) -> (R,H)
    if (stale)
      markAnalysesPreserved<Demand>();    // Deliberate negative control.
  }
};

int main() {
  MLIRContext context;
  context.disableMultithreading();
  context.loadDialect<func::FuncDialect>();
  for (bool lie : {false, true}) {
    constructed = 0;
    auto module = parseSourceString<ModuleOp>(R"(
      func.func private @project(tensor<2x2xf32>) -> tensor<2x2xf32>
      func.func private @post(tensor<2x2xf32>) -> tensor<2x2xf32>
      func.func private @add(tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
      func.func @fork(%h: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
        %p = func.call @project(%h) : (tensor<2x2xf32>) -> tensor<2x2xf32>
        %q = func.call @post(%h) : (tensor<2x2xf32>) -> tensor<2x2xf32>
        %r = func.call @add(%p,%q) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
        return %r, %p : tensor<2x2xf32>, tensor<2x2xf32>
      }
    )", &context);
    if (!module) return 1;
    llvm::outs() << (lie ? "incorrect preservation" : "invalidate") << "\n";
    PassManager pm(&context);
    auto &body = pm.nest<Fn>();
    body.addPass(std::make_unique<Observe>());
    body.addPass(std::make_unique<Change>(lie));
    body.addPass(std::make_unique<Observe>());
    if (failed(pm.run(*module)) || constructed != (lie ? 1 : 2)) return 1;
  }
}
