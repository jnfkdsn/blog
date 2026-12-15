#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

Value addOne(OpBuilder &b, Location loc, Value x) {
  Value one = b.create<arith::ConstantIntOp>(loc, 1, 32);
  return b.create<arith::AddIOp>(loc, x, one);
}

void buildCF(OpBuilder &b, func::FuncOp fn) {
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock();
  Value cond = entry->getArgument(0), x = entry->getArgument(1);
  Block *left = fn.addBlock(), *right = fn.addBlock();
  Block *join = fn.addBlock();
  Value selected = join->addArgument(x.getType(), loc);

  b.setInsertionPointToEnd(entry);
  b.create<cf::CondBranchOp>(loc, cond, left, right);
  b.setInsertionPointToEnd(left);
  Value inc = addOne(b, loc, x);
  b.create<cf::BranchOp>(loc, join, ValueRange{inc});
  b.setInsertionPointToEnd(right);
  b.create<cf::BranchOp>(loc, join, ValueRange{x});
  b.setInsertionPointToEnd(join);
  b.create<func::ReturnOp>(loc, selected);
}

void buildSCF(OpBuilder &b, func::FuncOp fn) {
  Location loc = fn.getLoc();
  Block *entry = fn.addEntryBlock();
  Value cond = entry->getArgument(0), x = entry->getArgument(1);
  b.setInsertionPointToEnd(entry);
  auto pick = b.create<scf::IfOp>(loc, TypeRange{x.getType()}, cond, true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(pick.thenBlock());
    Value inc = addOne(b, loc, x);
    b.create<scf::YieldOp>(loc, inc);
    b.setInsertionPointToStart(pick.elseBlock());
    b.create<scf::YieldOp>(loc, x);
  }
  b.create<func::ReturnOp>(loc, pick.getResult(0));
}

int main() {
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect,
                  cf::ControlFlowDialect, scf::SCFDialect>();
  OpBuilder b(&ctx);
  auto loc = b.getUnknownLoc();
  OwningOpRef<ModuleOp> mod = ModuleOp::create(loc);
  auto sig = b.getFunctionType({b.getI1Type(), b.getI32Type()}, {b.getI32Type()});
  b.setInsertionPointToEnd(mod->getBody());
  auto cf = b.create<func::FuncOp>(loc, "choose_increment", sig);
  auto scf = b.create<func::FuncOp>(loc, "choose_scf", sig);
  buildCF(b, cf);
  buildSCF(b, scf);
  if (failed(verify(*mod)))
    return 1;
  mod->print(llvm::outs());
  llvm::outs() << "\n";
}
