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
      t.getRank() < 1 || t.getRank() > 2)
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
  if (shape(0).size() != 2)
    return op->emitOpError("expected a matrix for the first operand");
  int64_t rows = shape(0)[0], cols = shape(0)[1];
  if (isa<MatmulOp>(op)) {
    if (shape(1).size() != 2 || cols != shape(1)[0])
      return op->emitOpError("expected [M,K] and [K,N] with the same K");
    cols = shape(1)[1];
  } else if (isa<BiasAddOp>(op)) {
    if (shape(1).size() != 1 || cols != shape(1)[0])
      return op->emitOpError("expected one bias per column");
  }
  auto want = RankedTensorType::get({rows, cols}, Float32Type::get(op->getContext()));
  if (!supported(want))
    return op->emitOpError("result byte size overflows i64");
  if (op->getResult(0).getType() != want)
    return op->emitOpError("inferred ") << want << ", got " << op->getResult(0).getType();
  return success();
}

LogicalResult MatmulOp::verify() { return inferAndCheck(*this); }
LogicalResult BiasAddOp::verify() { return inferAndCheck(*this); }
LogicalResult ReluOp::verify() { return inferAndCheck(*this); }
