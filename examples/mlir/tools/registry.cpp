#include "Advance.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

int main() {
  mlir::MLIRContext ctx;
  auto show = [&]() {
    llvm::outs() << "available=" << llvm::is_contained(ctx.getAvailableDialects(), "my")
                 << " loaded=" << (ctx.getLoadedDialect("my") != nullptr)
                 << " op=" << ctx.isOperationRegistered("my.advance") << "\n";
  };
  show();
  mlir::DialectRegistry r;
  r.insert<mlir::my::MyDialect>();
  ctx.appendDialectRegistry(r);
  show();
  if (!ctx.getOrLoadDialect("my")) return 1;
  show();

  // The input does not contain any arithmetic operation.
  ctx.getOrLoadDialect<mlir::func::FuncDialect>();
  auto m = mlir::parseSourceFile<mlir::ModuleOp>("discard.mlir", &ctx);
  if (!m) return 1;
  llvm::outs() << "arith before=" << bool(ctx.getLoadedDialect("arith"));
  registerAdvancePasses();
  mlir::PassManager pm(&ctx);
  if (mlir::failed(mlir::parsePassPipeline("my-expand", pm)) ||
      mlir::failed(pm.run(*m)))
    return 1;
  llvm::outs() << " after=" << bool(ctx.getLoadedDialect("arith")) << "\n";
}
