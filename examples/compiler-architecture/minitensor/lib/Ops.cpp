#include "mt/Ops.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include <limits>

using namespace mlir;
using namespace mlir::mt;
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

void MTDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}

bool mlir::mt::supported(Type type) {
  auto t = dyn_cast<RankedTensorType>(type);
  if (!t || !t.getElementType().isF32() || t.getEncoding() ||
      t.getRank() > 2)
    return false;
  int64_t bytes = 4;
  for (int64_t n : t.getShape()) {
    if (n <= 0 || n > std::numeric_limits<int64_t>::max() / bytes)
      return false;
    bytes *= n;
  }
  return true;
}

static LogicalResult inferAndCheck(Operation *op) {
  for (Type t : op->getOperandTypes())
    if (!supported(t))
      return op->emitOpError("requires plain, positive static f32 tensors with representable byte sizes");
  auto shape = [&](unsigned i) {
    return cast<RankedTensorType>(op->getOperand(i).getType()).getShape();
  };
  auto result = cast<RankedTensorType>(op->getResult(0).getType());
  if (!supported(result))
    return op->emitOpError("requires a positive static f32 result of rank 0 to 2 with representable size");
  if (isa<ConstantOp>(op)) {
    auto v = dyn_cast<DenseFPElementsAttr>(op->getAttr("value"));
    if (!v || v.getType() != result)
      return op->emitOpError("expected dense f32 data of the result type");
    return success();
  }

  SmallVector<int64_t> dims(shape(0));
  if (isa<MatmulOp>(op)) {
    if (dims.size() != 2 || shape(1).size() != 2 || dims[1] != shape(1)[0])
      return op->emitOpError("expected [M,K] and [K,N] with the same K");
    dims[1] = shape(1)[1];
  } else if (isa<BiasAddOp>(op)) {
    if (dims.size() != 2 || shape(1).size() != 1 || dims[1] != shape(1)[0])
      return op->emitOpError("expected one bias per column");
  } else if (isa<AddOp, SubOp, MulOp, DivOp>(op)) {
    if (shape(0) != shape(1))
      return op->emitOpError("requires equal shapes, broadcast explicitly");
  } else if (auto broadcast = dyn_cast<BroadcastOp>(op)) {
    auto axes = broadcast.getDims();
    if (axes.size() != dims.size())
      return op->emitOpError("expected one target axis per input dimension");
    int64_t previous = -1;
    for (auto [extent, axis] : llvm::zip(dims, axes)) {
      if (axis <= previous || axis >= result.getRank())
        return op->emitOpError("expected increasing in-range axes");
      if (extent != 1 && extent != result.getDimSize(axis))
        return op->emitOpError("incompatible broadcast extent");
      previous = axis;
    }
    return success();
  } else if (isa<SumOp, MaxOp>(op)) {
    int64_t axis = op->getAttrOfType<IntegerAttr>("axis").getInt();
    if (axis < 0 || axis >= int64_t(dims.size()))
      return op->emitOpError("expected normalized reduction axis in range");
    if (op->getAttrOfType<BoolAttr>("keepdims").getValue())
      dims[axis] = 1;
    else
      dims.erase(dims.begin() + axis);
  } else if (isa<TransposeOp>(op)) {
    if (dims.size() != 2)
      return op->emitOpError("transpose requires a matrix");
    std::swap(dims[0], dims[1]);
  } else if (isa<ReshapeOp>(op)) {
    if (cast<RankedTensorType>(op->getOperand(0).getType()).getNumElements() != result.getNumElements())
      return op->emitOpError("reshape changes element count");
    return success();
  } else if (!isa<ReluOp, RsqrtOp>(op)) {
    return op->emitOpError("missing shape rule");
  }
  auto want = RankedTensorType::get(dims, Float32Type::get(op->getContext()));
  if (!supported(want))
    return op->emitOpError("result byte size overflows i64");
  if (op->getResult(0).getType() != want)
    return op->emitOpError("inferred ") << want << ", got " << op->getResult(0).getType();
  return success();
}

LogicalResult MatmulOp::verify() { return inferAndCheck(*this); }
LogicalResult BiasAddOp::verify() { return inferAndCheck(*this); }
LogicalResult RsqrtOp::verify() { return inferAndCheck(*this); }
LogicalResult ReluOp::verify() { return inferAndCheck(*this); }
LogicalResult AddOp::verify() { return inferAndCheck(*this); }
LogicalResult SubOp::verify() { return inferAndCheck(*this); }
LogicalResult MulOp::verify() { return inferAndCheck(*this); }
LogicalResult DivOp::verify() { return inferAndCheck(*this); }
LogicalResult ConstantOp::verify() { return inferAndCheck(*this); }
LogicalResult BroadcastOp::verify() { return inferAndCheck(*this); }
LogicalResult SumOp::verify() { return inferAndCheck(*this); }
LogicalResult MaxOp::verify() { return inferAndCheck(*this); }
LogicalResult TransposeOp::verify() { return inferAndCheck(*this); }
LogicalResult ReshapeOp::verify() { return inferAndCheck(*this); }
