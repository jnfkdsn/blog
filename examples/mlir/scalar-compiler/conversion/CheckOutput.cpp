// Representation boundaries of the scalar compiler, not a general LLVM verifier.
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;

namespace {
struct CheckOutput : PassWrapper<CheckOutput, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckOutput)
  CheckOutput() = default;
  CheckOutput(const CheckOutput &other) : PassWrapper(other) {}
  StringRef getArgument() const final { return "course-check-output"; }
  Option<bool> llvmStage{*this, "llvm", llvm::cl::init(false),
                         llvm::cl::desc("Check the LLVM dialect handoff")};

  bool permitted(Operation *op) const {
    if (isa<ModuleOp>(op)) return true;
    if (!op->isRegistered()) return false;
    StringRef dialect = op->getName().getDialectNamespace();
    if (llvmStage) return dialect == "llvm";
    return dialect == "arith" || dialect == "scf" || dialect == "cf" ||
           dialect == "func";
  }

  void runOnOperation() final {
    WalkResult status = getOperation().walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (!permitted(op)) {
        op->emitOpError("unexpected operation at ")
            << (llvmStage ? "LLVM" : "integer") << " handoff";
        return WalkResult::interrupt();
      }

      auto check = [&](TypeRange types, StringRef position) {
        for (Type t : types) {
          if (t.isSignlessInteger(1) || t.isSignlessInteger(32)) continue;
          op->emitOpError("unexpected ") << position << " type " << t
                                         << " (expected i1 or i32)";
          return false;
        }
        return true;
      };
      // A declaration has no entry block; its signature is still a contract.
      if (auto fn = dyn_cast<FunctionOpInterface>(op))
        if (!check(fn.getArgumentTypes(), "parameter") ||
            !check(fn.getResultTypes(), "return"))
          return WalkResult::interrupt();
      if (!check(op->getOperandTypes(), "operand") ||
          !check(op->getResultTypes(), "result"))
        return WalkResult::interrupt();
      for (Region &region : op->getRegions())
        for (Block &block : region)
          if (!check(block.getArgumentTypes(), "block argument"))
            return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (status.wasInterrupted()) return signalPassFailure();
    markAllAnalysesPreserved();
  }
};
} // namespace

void registerOutputCheck(DialectRegistry &registry) {
  registry.insert<LLVM::LLVMDialect>();
  PassRegistration<CheckOutput>();
}
