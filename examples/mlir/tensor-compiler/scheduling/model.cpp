#include "MyOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/TilingInterface.h"
using namespace mlir;

namespace {
// One iteration computes exactly one output. This model handles plain tensors.
// The caller supplies in-bounds unit-stride tiles in global coordinates.
struct AddOneTiles : TilingInterface::ExternalModel<AddOneTiles, my::AddOneOp> {
  SmallVector<utils::IteratorType> getLoopIteratorTypes(Operation *) const {
    return {utils::IteratorType::parallel, utils::IteratorType::parallel};
  }

  SmallVector<Range> getIterationDomain(Operation *op, OpBuilder &b) const {
    auto x = cast<my::AddOneOp>(op).getInput();
    SmallVector<Range> domain;
    for (auto size : tensor::getMixedSizes(b, op->getLoc(), x))
      domain.push_back({b.getIndexAttr(0), size, b.getIndexAttr(1)});
    return domain;
  }

  LogicalResult getResultTilePosition(Operation *, OpBuilder &, unsigned result,
      ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes,
      SmallVector<OpFoldResult> &outOffsets,
      SmallVector<OpFoldResult> &outSizes) const {
    if (result || offsets.size() != 2 || sizes.size() != 2) return failure();
    outOffsets.assign(offsets.begin(), offsets.end());
    outSizes.assign(sizes.begin(), sizes.end());
    return success();
  }

  FailureOr<TilingResult> getTiledImplementation(Operation *op, OpBuilder &b,
      ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes) const {
    auto x = cast<my::AddOneOp>(op).getInput();
    if (x.getType().getEncoding() || offsets.size() != 2 || sizes.size() != 2)
      return failure();
    SmallVector<OpFoldResult> strides(2, b.getIndexAttr(1));
    auto slice = b.create<tensor::ExtractSliceOp>(op->getLoc(), x, offsets, sizes, strides);
    auto local = b.create<my::AddOneOp>(op->getLoc(), slice.getType(), slice);
    return TilingResult{{local}, {local.getResult()}, {slice}};
  }

  FailureOr<TilingResult> generateResultTileValue(Operation *op, OpBuilder &b,
      unsigned result, ArrayRef<OpFoldResult> offsets,
      ArrayRef<OpFoldResult> sizes) const {
    if (result) return failure();
    // The inverse of the result map is also the identity here.
    return getTiledImplementation(op, b, offsets, sizes);
  }
};
} // namespace

void registerAddOneTiling(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, my::MyDialect *) {
    my::AddOneOp::attachInterface<AddOneTiles>(*ctx);
  });
}
