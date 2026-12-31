// Extend the single function printed by build. Output comments are also legal
// MLIR, so the successful result can be passed directly to mlir-opt.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <iterator>
using namespace mlir;

static void report(StringRef phase, Value y) {
  auto *def = y.getDefiningOp();
  llvm::outs() << "// " << phase << "  in-block=" << (def->getBlock() != nullptr)
               << " uses(y)=" << std::distance(y.use_begin(), y.use_end()) << "\n";
}

int main(int argc, char **argv) {
  bool late = argc == 3 && StringRef(argv[2]) == "--late";
  if (argc != 2 && !late) {
    llvm::errs() << "usage: placement add.mlir [--late]\n";
    return 2;
  }
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect>();
  auto mod = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!mod)
    return 1;
  auto fn = mod->lookupSymbol<func::FuncOp>("add_one");
  if (!fn || !llvm::hasSingleElement(mod->getBody()->getOperations()) ||
      !llvm::hasSingleElement(fn.getBody())) {
    llvm::errs() << "expected the module produced by build\n";
    return 1;
  }
  auto ret = dyn_cast<func::ReturnOp>(fn.front().back());
  if (!ret || ret.getNumOperands() != 1)
    return 1;
  Value y = ret.getOperand(0);
  auto first = y.getDefiningOp<arith::AddIOp>();
  if (!first || !y.hasOneUse() || !y.getType().isSignlessInteger(32)) {
    llvm::errs() << "expected return of a single-use i32 sum\n";
    return 1;
  }
  fn.setName("double_next");
  OpBuilder b(&ctx);
  b.setInsertionPoint(ret);
  report("original", y);
  auto twice = b.create<arith::AddIOp>(ret.getLoc(), y, y);
  report("inserted", y);
  ret->setOperand(0, twice.getResult());
  report("rewired ", y);

  // Keep both operands intact. Neither verification nor lowering should
  // run while the producer is detached. Both paths put it back exactly once.
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(twice);
    first->remove();
    report("detached", y);
    if (!late)
      b.insert(first);
  }
  // The saved position is BEFORE the return, now AFTER the second addition.
  if (late)
    b.insert(first);
  report("restored", y);
  llvm::outs() << "// before-return=" << (b.getInsertionPoint() == ret->getIterator())
               << " def-before-user=" << first->isBeforeInBlock(twice) << "\n";
  if (failed(verify(*mod)))
    return 1;
  mod->print(llvm::outs());
  llvm::outs() << "\n";
}
