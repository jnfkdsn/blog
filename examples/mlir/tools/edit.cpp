#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
int main(int argc, char **argv) {
  bool trace = argc == 3 && llvm::StringRef(argv[2]) == "--trace-edit";
  if (!trace && argc != 2) return 1;
  DialectRegistry r;
  r.insert<func::FuncDialect, arith::ArithDialect>();
  MLIRContext ctx(r);
  auto m = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!m) return 1;
  auto f = m->lookupSymbol<func::FuncOp>("lookup");
  if (!f || f.empty()) return 1;
  auto adds = f.front().getOps<arith::AddIOp>();
  if (adds.empty()) return 1;
  arith::AddIOp add = *adds.begin();
  if (!add.getType().isSignlessInteger(32)) return 1;
  OpBuilder b(add);
  auto c = b.create<arith::ConstantIntOp>(add.getLoc(), 8, 32);
  add->setOperand(1, c);
  if (failed(verify(*m))) return 1;
  if (trace) m->print(llvm::errs());
  PassManager pm(&ctx);
  pm.addPass(createCanonicalizerPass());
  if (failed(pm.run(*m))) return 1;
  m->print(llvm::outs());
}
