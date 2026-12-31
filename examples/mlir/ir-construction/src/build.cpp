#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

int main(int argc, char **argv) {
  StringRef mode = argc > 1 ? argv[1] : "";
  if (argc > 2 || (!mode.empty() && mode != "--locations" &&
                   mode != "--unfinished" && mode != "--return-x" &&
                   mode != "--mixed-width")) {
    llvm::errs() << "usage: build [--locations|--unfinished|--return-x|--mixed-width]\n";
    return 2;
  }
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect>();
  OpBuilder b(&ctx);
  auto at = [&](unsigned line, unsigned col) {
    return FileLineColLoc::get(&ctx, "add.toy", line, col);
  };

  OwningOpRef<ModuleOp> mod = ModuleOp::create(at(1, 1));
  b.setInsertionPointToEnd(mod->getBody());
  auto i32 = b.getI32Type();
  auto sig = b.getFunctionType({i32}, {i32});
  auto fn = b.create<func::FuncOp>(at(1, 1), "add_one", sig);
  Block *entry = fn.addEntryBlock();
  Value x = entry->getArgument(0);

  b.setInsertionPointToEnd(entry);
  auto attr = mode == "--mixed-width" ? b.getI64IntegerAttr(1) : b.getI32IntegerAttr(1);
  Value one = b.create<arith::ConstantOp>(at(2, 20), attr);
  auto add = b.create<arith::AddIOp>(at(2, 18), x, one);
  Operation *op = add.getOperation();
  Value y = add.getResult();
  if (mode == "--mixed-width") {
    llvm::outs() << "before verify: " << x.getType() << ", " << one.getType()
                 << " -> " << y.getType() << "\n";
    llvm::outs().flush();
  }
  if (add.getLhs() != op->getOperand(0) ||
      add.getRhs() != op->getOperand(1) ||
      y != op->getResult(0) ||
      y.getDefiningOp() != op)
    return 1;
  if (mode != "--unfinished")
    b.create<func::ReturnOp>(at(3, 3), mode == "--return-x" ? x : y);

  if (failed(verify(*mod)))
    return 1;
  OpPrintingFlags flags;
  if (mode == "--locations")
    flags.enableDebugInfo();
  mod->print(llvm::outs(), flags);
  llvm::outs() << "\n";
}
