// A microscope for fixed examples, not a pass on arbitrary input.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Parser/Parser.h"

using namespace mlir;
static LogicalResult edit(ModuleOp module, StringRef mode) {
  if (mode == "rename") {
    SymbolTable table(module);
    auto step = table.lookup("step");
    if (!step || table.lookup("advance"))
      return failure();
    return table.rename(step, "advance");
  }
  if (mode == "split" || mode == "missing") {
    auto fn = module.lookupSymbol<func::FuncOp>("update");
    if (!fn || fn.isExternal())
      return failure();
    Block &join = fn.getBody().back();
    if (join.getNumArguments() != 1 || join.empty())
      return failure();
    auto add = dyn_cast<arith::AddIOp>(join.front());
    auto v = join.getArgument(0);
    if (!add || add.getLhs() != v || add.getRhs() != v)
      return failure();
    SmallVector<cf::BranchOp> incoming;
    for (Block *pred : join.getPredecessors()) {
      auto br = dyn_cast<cf::BranchOp>(pred->getTerminator());
      if (!br || br.getDestOperands().size() != 1)
        return failure();
      incoming.push_back(br);
    }
    if (incoming.size() != 2)
      return failure();
    // Fixed example outside a rewrite driver. Verify once the edit is complete.
    auto second = join.addArgument(v.getType(), v.getLoc());
    for (cf::BranchOp br : incoming) {
      Value actual = br.getDestOperands().front();
      br.getDestOperandsMutable().append(actual);
      if (mode == "missing")
        break;
    }
    add.getRhsMutable().set(second);
    return success();
  }
  auto fn = module.lookupSymbol<func::FuncOp>("distance");
  if (!fn || fn.isExternal() || fn.getNumArguments() != 2)
    return failure();
  auto *ret = fn.front().getTerminator();
  if (!isa<func::ReturnOp>(ret) || ret->getNumOperands() != 1)
    return failure();
  auto choice = ret->getOperand(0).getDefiningOp<scf::IfOp>();
  if (!choice)
    return failure();
  auto cmp = choice.getCondition().getDefiningOp<arith::CmpIOp>();
  auto neg = dyn_cast<arith::SubIOp>(choice.getThenRegion().front().front());
  if (!cmp || !neg)
    return failure();

  IRRewriter rw(fn.getContext());
  if (mode == "move" || mode == "late") {
    if (mode == "move")
      rw.moveOpBefore(neg, choice);
    else
      rw.moveOpBefore(neg, ret); // bad: its use is nested in the earlier if
    return success();
  }
  if (mode != "clone" && mode != "forgot")
    return failure();
  rw.setInsertionPoint(ret);
  IRMapping map;
  map.map(fn.getArgument(0), fn.getArgument(1));
  if (mode == "clone")
    rw.clone(*cmp, map); // records old condition -> new condition
  Operation *copy = rw.clone(*choice, map);
  Value diff = rw.create<arith::SubIOp>(ret->getLoc(), choice.getResult(0),
                                         copy->getResult(0));
  rw.modifyOpInPlace(ret, [&] { ret->setOperand(0, diff); });
  return success();
}

int main(int argc, char **argv) {
  if (argc != 3) {
    llvm::errs() << "objects move|late|clone|forgot|split|missing|effects|uses|rename file.mlir\n";
    return 1;
  }
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect, memref::MemRefDialect,
                  scf::SCFDialect, cf::ControlFlowDialect>();
  auto mod = parseSourceFile<ModuleOp>(argv[2], &ctx);
  if (!mod || failed(verify(*mod)))
    return 1;
  StringRef mode(argv[1]);
  if (mode == "effects") {
    mod->walk([](Operation *op) {
      if (isa<ModuleOp, func::FuncOp>(op) || op->hasTrait<OpTrait::IsTerminator>())
        return;
      llvm::outs() << op->getName() << " free=" << isMemoryEffectFree(op)
                   << " spec=" << isSpeculatable(op)
                   << " dead-if-unused=" << wouldOpBeTriviallyDead(op)
                   << " dead=" << isOpTriviallyDead(op) << "\n";
    });
    return 0;
  }
  if (mode == "uses") {
    mod->walk([](arith::AddIOp add) {
      for (OpOperand &slot : add.getResult().getUses())
        llvm::outs() << slot.getOwner()->getName() << "[" << slot.getOperandNumber() << "]\n";
    });
    return 0;
  }
  if (failed(edit(*mod, mode))) {
    llvm::errs() << "expected an object example and matching action\n";
    return 1;
  }
  if (failed(verify(*mod)))
    return 1;
  mod->print(llvm::outs());
  return 0;
}
