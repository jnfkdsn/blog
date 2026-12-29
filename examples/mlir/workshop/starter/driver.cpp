// This empty pass lets you check registration and run the tool before editing it.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

using namespace mlir;

namespace {
struct CapPass : PassWrapper<CapPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CapPass)
  StringRef getArgument() const final { return "ws-cap"; }
  StringRef getDescription() const final { return "Workshop 2: conditional assignment"; }
  void runOnOperation() override {
    // TODO: define your rewrite and its preconditions.
  }
};

// An observer only. It knows no source patterns and does not rewrite IR.
struct Inspect1D : PassWrapper<Inspect1D, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Inspect1D)
  StringRef getArgument() const final { return "ws-inspect-1d"; }
  StringRef getDescription() const final { return "Report dynamic rank-one tensor uses"; }
  void runOnOperation() override {
    bool found = false;
    getOperation().walk([&](Operation *consumer) {
      for (auto &operand : consumer->getOpOperands()) {
        Value value = operand.get();
        auto type = dyn_cast<RankedTensorType>(value.getType());
        if (!type || type.getRank() != 1 || !type.isDynamicDim(0))
          continue;
        found = true;
        auto *producer = value.getDefiningOp();
        llvm::errs() << (producer ? producer->getName().getStringRef() : "block argument")
                     << " -> " << consumer->getName() << " operand "
                     << operand.getOperandNumber() << " : " << type << "\n";
      }
    });
    if (!found) {
      getOperation().emitError("expected a use of a dynamic rank-one tensor");
      signalPassFailure();
    }
  }
};
// Labs 3–5: register the dialect that reads your operations and the passes
// that consume them. Keep ws-cap available for independent replay.
void registerWorkshop(DialectRegistry &registry) {
  // TODO: insert your dialect and register your passes.
}
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                  func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  registry.insert<bufferization::BufferizationDialect, linalg::LinalgDialect,
                  tensor::TensorDialect, vector::VectorDialect>();
  PassRegistration<CapPass>();
  PassRegistration<Inspect1D>();
  registerWorkshop(registry);
  return failed(MlirOptMain(argc, argv, "MLIR compiler workshop\n", registry));
}
