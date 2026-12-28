// Isolate one helper from the full transform pipeline. A refusal here does
// not imply that another tiling strategy could not compute these elements.
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
using namespace mlir;

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  DialectRegistry registry;
  linalg::registerTilingInterfaceExternalModels(registry);
  MLIRContext ctx(registry);
  ctx.loadDialect<affine::AffineDialect, arith::ArithDialect,
                  func::FuncDialect, linalg::LinalgDialect, tensor::TensorDialect>();
  auto m = parseSourceFile<ModuleOp>(argv[1], &ctx);
  if (!m || failed(verify(*m)))
    return 1;
  SmallVector<tensor::ExtractSliceOp> slices;
  m->walk([&](tensor::ExtractSliceOp op) { slices.push_back(op); });
  if (slices.size() != 2)
    return 1;
  for (auto slice : slices) {
    auto producer = cast<OpResult>(slice.getSource());
    if (!isa<TilingInterface>(producer.getOwner()))
      return 1;
    OpBuilder b(slice);
    auto result = tensor::replaceExtractSliceWithTiledProducer(b, slice, producer);
    auto stride = slice.getStaticStrides().back();
    llvm::errs() << "column stride " << stride << ": "
                 << (succeeded(result) ? "tiled" : "refused") << "\n";
    if (succeeded(result)) {
      if (result->tiledValues.size() != 1 ||
          result->tiledValues[0].getType() != slice.getType())
        return 1;
      slice.getResult().replaceAllUsesWith(result->tiledValues[0]);
      slice.erase();
    }
  }
  if (failed(verify(*m)))
    return 1;
  m->print(llvm::outs());
  llvm::outs() << "\n";
}
