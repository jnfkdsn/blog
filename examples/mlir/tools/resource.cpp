// A consumer for just the two-element table in table.mlir.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"

using namespace mlir;
int main(int argc, char **argv) {
  if (argc != 2) return 1;
  DialectRegistry r;
  r.insert<arith::ArithDialect, func::FuncDialect>();
  MLIRContext ctx(r);
  auto m = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!m) return 1;
  auto f = m->lookupSymbol<func::FuncOp>("steps");
  if (!f || !f.getBody().hasOneBlock()) return 1;
  auto ret = dyn_cast<func::ReturnOp>(f.front().getTerminator());
  if (!ret || ret.getNumOperands() != 1) return 1;
  auto c = ret.getOperand(0).getDefiningOp<arith::ConstantOp>();
  if (!c) return 1;
  auto attr = dyn_cast<DenseI32ResourceElementsAttr>(c.getValue());
  if (!attr || attr.getType().getNumElements() != 2) return 1;
  auto values = attr.tryGetAsArrayRef();
  if (!values) {
    llvm::errs() << "missing steps data\n";
    return 1;
  }
  if (values->size() != 2) return 1;
  llvm::outs() << (*values)[0] << " " << (*values)[1] << "\n";
}
