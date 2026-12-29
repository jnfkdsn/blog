// This empty pass lets you check registration and run the tool before editing it.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<arith::ArithDialect, cf::ControlFlowDialect,
                  func::FuncDialect, memref::MemRefDialect, scf::SCFDialect>();
  PassRegistration<CapPass>();
  return failed(MlirOptMain(argc, argv, "MLIR compiler workshop\n", registry));
}
