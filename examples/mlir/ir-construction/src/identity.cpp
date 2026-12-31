// All modules stay alive until after the last comparison.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

static func::FuncOp findAdd(ModuleOp module) {
  auto fn = module.lookupSymbol<func::FuncOp>("add_one");
  if (!fn || fn.isDeclaration() || fn.getNumArguments() != 1 ||
      !fn.getArgument(0).getType().isSignlessInteger(32)) {
    llvm::errs() << "expected an @add_one definition with one i32 argument\n";
    return {};
  }
  return fn;
}

static void compare(StringRef label, func::FuncOp a, func::FuncOp b) {
  Value x = a.getArgument(0), other = b.getArgument(0);
  llvm::outs() << label << "  context=" << (a.getContext() == b.getContext())
               << " type=" << (x.getType() == other.getType())
               << " func=" << (a.getOperation() == b.getOperation())
               << " arg=" << (x == other);
  // Compare closed functions within ONE context. The files have different
  // locations, so compare the IR without its source coordinates.
  if (a.getContext() == b.getContext()) {
    bool same = OperationEquivalence::isEquivalentTo(
        a, b, OperationEquivalence::IgnoreLocations);
    llvm::outs() << " structure=" << same;
  }
  llvm::outs() << "\n";
}

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) {
    llvm::errs() << "usage: identity file.mlir [another.mlir]\n";
    return 2;
  }
  MLIRContext ctx, other;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect>();
  other.loadDialect<func::FuncDialect, arith::ArithDialect>();
  auto original = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!original)
    return 1;
  std::string text;
  llvm::raw_string_ostream os(text);
  original->print(os, OpPrintingFlags().printGenericOpForm());
  auto local = parseSourceString<ModuleOp>(text, &ctx);
  auto remote = parseSourceString<ModuleOp>(text, &other);
  if (!local || !remote)
    return 1;
  auto fn = findAdd(*original), copy = findAdd(*local), fresh = findAdd(*remote);
  if (!fn || !copy || !fresh)
    return 1;
  auto handle = fn;
  compare("handle", fn, handle);
  compare("local ", fn, copy);
  compare("remote", fn, fresh);
  if (argc == 3) {
    auto input = parseSourceFile<ModuleOp>(argv[2], &ctx);
    if (!input)
      return 1;
    auto candidate = findAdd(*input);
    if (!candidate)
      return 1;
    compare("file  ", fn, candidate);
  }
}
