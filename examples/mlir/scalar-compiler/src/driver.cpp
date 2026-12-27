#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#ifdef COURSE_WITH_MY
void registerMy(mlir::DialectRegistry &);
#endif
#ifdef COURSE_WITH_FLOW
void registerFlow(mlir::DialectRegistry &);
#endif
#ifdef COURSE_WITH_CONVERSION
void registerConversionLessons();
void registerOutputCheck(mlir::DialectRegistry &);
#endif
void registerDirect();
void registerPattern();
void registerChecks();

int main(int argc, char **argv) {
#ifdef COURSE_WITH_CONVERSION
  registerConversionLessons();
#endif
  registerDirect();
  registerPattern();
  registerChecks();
  mlir::registerCanonicalizer();
  mlir::DialectRegistry registry;
#ifdef COURSE_WITH_CONVERSION
  registerOutputCheck(registry);
#endif
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::scf::SCFDialect, mlir::cf::ControlFlowDialect>();
#ifdef COURSE_WITH_MY
  registerMy(registry);
#endif
#ifdef COURSE_WITH_FLOW
  registerFlow(registry);
#endif
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Scalar compiler\n", registry));
}
