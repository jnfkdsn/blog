#include "mlir/IR/BuiltinOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

static void showSource(OpOperand &slot) {
  auto &out = llvm::outs();
  Value v = slot.get();
  if (auto arg = dyn_cast<BlockArgument>(v))
    out << "block argument " << arg.getArgNumber();
  else
    out << v.getDefiningOp()->getName() << " result "
        << cast<OpResult>(v).getResultNumber();
}

int main(int argc, char **argv) {
  if (argc != 2) {
    llvm::errs() << "usage: inspect file.mlir\n";
    return 2;
  }
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect,
                  cf::ControlFlowDialect, scf::SCFDialect>();
  auto mod = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!mod)
    return 1;

  // Report each addition, then count uses of the enclosing function's inputs.
  mod->walk([](arith::AddIOp add) {
    auto &out = llvm::outs();
    auto fn = add->getParentOfType<func::FuncOp>();
    if (!fn)
      return;
    out << "@" << fn.getName() << "  " << add->getName() << "\n";
    for (OpOperand &slot : add->getOpOperands()) {
      Value v = slot.get();
      out << "  operand " << slot.getOperandNumber() << " <- ";
      showSource(slot);
      if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
        auto integer = dyn_cast<IntegerAttr>(c.getValue());
        if (integer && v.getType().isSignlessInteger(32) && integer.getInt() == 1)
          out << " [i32 one]";
      }
      out << "\n";
    }
    for (BlockArgument x : fn.getArguments()) {
      unsigned uses = 0, users = 0;
      llvm::SmallPtrSet<Operation *, 4> distinct;
      for (OpOperand &use : x.getUses())
        ++uses;
      for (Operation *user : x.getUsers()) {
        distinct.insert(user);
        ++users;
      }
      out << "  argument " << x.getArgNumber() << ": uses=" << uses
          << " users=" << users << " distinct=" << distinct.size() << "\n";
    }
  });
}
