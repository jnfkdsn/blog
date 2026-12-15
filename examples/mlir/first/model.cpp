// Run on the supplied modules only. Dump observations, or print a renamed copy.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

static void describe(func::FuncOp fn) {
  auto &out = llvm::outs();
  out << "@" << fn.getName() << "  operands results regions successors\n";
  fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    out << "  " << op->getName() << "  "
        << op->getNumOperands() << " " << op->getNumResults() << " "
        << op->getNumRegions() << " " << op->getNumSuccessors() << "\n";
  });
  if (fn.getName() == "choose_scf") {
    Value x = fn.getArgument(1);
    for (Operation *user : x.getUsers())
      out << "  x used by " << user->getName()
          << " inside " << user->getParentOp()->getName() << "\n";
  }
  if (fn.getName() == "same_target") {
    fn.walk([&](cf::CondBranchOp br) {
      Operation *op = br.getOperation();
      Block *yes = op->getSuccessor(0);
      Block *no = op->getSuccessor(1);
      Value a = br.getTrueDestOperands()[0];
      Value b = br.getFalseDestOperands()[0];
      out << "  same target=" << (yes == no)
          << " block parameters=" << yes->getNumArguments() << "\n";
      out << "  entry parameters by edge: "
          << cast<BlockArgument>(a).getArgNumber() << " "
          << cast<BlockArgument>(b).getArgNumber() << "\n";
    });
  }
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3)
    return 2;
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect, cf::ControlFlowDialect,
                  scf::SCFDialect, memref::MemRefDialect>();
  auto input = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!input)
    return 1;
  ModuleOp mod = *input;
  SymbolTable table(mod);
  auto step = table.lookup<func::FuncOp>("step");
  auto mark = table.lookup<func::FuncOp>("mark");
  if (argc == 3) {
    if (StringRef(argv[2]) != "--rename" || !step || table.lookup("advance"))
      return 2;
    if (failed(table.rename(step, "advance")) || failed(verify(mod)))
      return 1;
    mod.print(llvm::outs());
    llvm::outs() << "\n";
    return 0;
  }
  mod.walk([](func::FuncOp fn) { describe(fn); });
  if (!step || !mark)
    return 0;
  // Compare lookup from the top-level function and from inside @lib.
  auto path = mark->getAttrOfType<SymbolRefAttr>("demo.ref");
  if (!path)
    return 1;
  Operation *target = SymbolTable::lookupNearestSymbolFrom(mark, path);
  if (!target || target == step.getOperation())
    return 1;
  auto uses = SymbolTable::getSymbolUses(step, mod);
  if (!uses)
    return 1;
  for (auto use : *uses)
    llvm::outs() << "@step reference: " << use.getUser()->getName() << "\n";
  mod.walk([&](func::CallOp call) {
    auto fn = call->getParentOfType<func::FuncOp>();
    Operation *callee = SymbolTable::lookupNearestSymbolFrom(call, call.getCalleeAttr());
    llvm::outs() << "@" << fn.getName() << " calls "
                 << (callee == target ? "same as @lib::@step"
                     : callee == step.getOperation() ? "outer @step" : "unknown") << "\n";
  });
}
