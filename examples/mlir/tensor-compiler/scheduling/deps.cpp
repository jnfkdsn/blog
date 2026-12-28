// Query the single store -> load pair in each of the supplied examples.
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;
using namespace mlir::affine;

int main(int argc, char **argv) {
  MLIRContext ctx;
  ctx.loadDialect<AffineDialect, arith::ArithDialect, func::FuncDialect,
                  scf::SCFDialect>();
  if (argc != 2) return 1;
  auto m = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!m) return 1;
  SmallVector<AffineLoadOp> reads;
  SmallVector<AffineStoreOp> writes;
  m->walk([&](AffineLoadOp op) { reads.push_back(op); });
  m->walk([&](AffineStoreOp op) { writes.push_back(op); });
  if (writes.size() != 1 || reads.size() != 1) return 1;
  MemRefAccess src(writes[0]), dst(reads[0]);
  // The last query tests the statement order in a single iteration.
  unsigned common = getNumCommonSurroundingLoops(*src.opInst, *dst.opInst);
  for (unsigned depth = 1; depth <= common + 1; ++depth) {
    SmallVector<DependenceComponent, 2> delta;
    auto result = checkMemrefAccessDependence(src, dst, depth, nullptr, &delta);
    llvm::outs() << "store -> load depth " << depth << ": ";
    switch (result.value) {
    case DependenceResult::Failure: llvm::outs() << "Failure"; break;
    case DependenceResult::NoDependence: llvm::outs() << "NoDependence"; break;
    case DependenceResult::HasDependence:
      llvm::outs() << "HasDependence";
      for (auto &d : delta) {
        auto show = [](auto value) { return value ? std::to_string(*value) : "?"; };
        llvm::outs() << " [" << show(d.lb) << "," << show(d.ub) << "]";
      }
    }
    llvm::outs() << "\n";
  }
}
