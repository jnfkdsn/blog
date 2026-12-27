#include "MyOps.h"
#include "NodeType.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"
#include <limits>
using namespace mlir;
using namespace mlir::my;
#include "MyDialect.cpp.inc"
#include "MyTypeInterfaces.cpp.inc"
#define GET_TYPEDEF_CLASSES
#include "MyTypes.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "MyAttrs.cpp.inc"
#include "MyInterfaces.cpp.inc"
#define GET_OP_CLASSES
#include "MyOps.cpp.inc"
void MyDialect::initialize() {
 addTypes<NodeType>();
 addTypes<
#define GET_TYPEDEF_LIST
#include "MyTypes.cpp.inc"
 >();
 addAttributes<
#define GET_ATTRDEF_LIST
#include "MyAttrs.cpp.inc"
 >();
 addOperations<
#define GET_OP_LIST
#include "MyOps.cpp.inc"
 >();
}
static LogicalResult verifyBounds(function_ref<InFlightDiagnostic()> emitError, int64_t lower, int64_t upper) {
 if (lower < std::numeric_limits<int32_t>::min() || upper > std::numeric_limits<int32_t>::max() || lower > upper)
   return emitError() << "expected ordered bounds within signed i32 range";
 return success();
}

LogicalResult ClampOp::verify() {
 if (getLowerAttr().getValue().sgt(getUpperAttr().getValue()))
   return emitOpError("requires lower <= upper");
 return success();
}
int64_t ClampOp::getMinimum() { return getLowerAttr().getInt(); }
int64_t ClampOp::getMaximum() { return getUpperAttr().getInt(); }

LogicalResult RangeType::verify(function_ref<InFlightDiagnostic()> emitError, int64_t lower, int64_t upper) {
 return verifyBounds(emitError, lower, upper);
}
LogicalResult BoundsAttr::verify(function_ref<InFlightDiagnostic()> emitError, int64_t lower, int64_t upper) {
 return verifyBounds(emitError, lower, upper);
}

LogicalResult LimitOp::verify() {
 auto range = getResult().getType();
 auto bounds = getBounds();
 if (range.getLower() != bounds.getLower() || range.getUpper() != bounds.getUpper())
   return emitOpError("result range must match bounds attribute");
 return success();
}
int64_t LimitOp::getMinimum() { return getBounds().getLower(); }
int64_t LimitOp::getMaximum() { return getBounds().getUpper(); }
LogicalResult OpaqueClampOp::verify() {
 if (getLowerAttr().getValue().sgt(getUpperAttr().getValue()))
   return emitOpError("requires lower <= upper");
 return success();
}

ParseResult IdentityOp::parse(OpAsmParser &parser, OperationState &result) {
 OpAsmParser::UnresolvedOperand input;
 Type type;
 if (parser.parseKeyword("same") || parser.parseOperand(input) ||
     parser.parseOptionalAttrDict(result.attributes) || parser.parseColonType(type) ||
     parser.resolveOperand(input, type, result.operands))
   return failure();
 result.addTypes(type);
 return success();
}
void IdentityOp::print(OpAsmPrinter &printer) {
 printer << " same " << getInput();
 printer.printOptionalAttrDict((*this)->getAttrs());
 printer << " : " << getInput().getType();
}
LogicalResult TileType::verify(function_ref<InFlightDiagnostic()> emitError,
                               ArrayRef<int64_t> shape) {
  int64_t bytes=4;
  if (shape.empty()) return emitError() << "requires a nonempty static shape";
  for (int64_t dim : shape) {
    if (dim<=0 || dim>std::numeric_limits<int64_t>::max()/bytes)
      return emitError() << "requires positive dimensions and representable byte count";
    bytes*=dim;
  }
  return success();
}
int64_t TileType::getPayloadBytes() const {
  int64_t bytes=4;
  for (int64_t dim : getShape()) bytes*=dim;
  return bytes;
}
LogicalResult WeightedSumOp::verify() {
  if (getInputs().size()!=getWeights().size())
    return emitOpError("requires equal input and weight counts");
  return success();
}
LogicalResult GroupSumOp::verify() {
  if (getGroups().size()!=getNumResults())
    return emitOpError("requires one result per group");
  return success();
}

LogicalResult AddOneOp::verify() {
  if (getInput().getType().getRank() != 2)
    return emitOpError("requires a rank-two f32 tensor");
  return success();
}

LogicalResult AddOneOp::reifyResultShapes(OpBuilder &b,
                                          ReifiedRankedShapedTypeDims &shapes) {
  auto type = getInput().getType();
  auto &dims = shapes.emplace_back();
  for (int64_t i = 0; i < type.getRank(); ++i)
    if (type.isDynamicDim(i))
      dims.push_back(b.create<tensor::DimOp>(getLoc(), getInput(), i).getResult());
    else
      dims.push_back(b.getIndexAttr(type.getDimSize(i)));
  return success();
}

// The optional guard selects a path. Only the input travels along the edge.
OperandRange ScopeOp::getEntrySuccessorOperands(RegionBranchPoint point) {
  return getOperation()->getOperands().take_front(1);
}
void ScopeOp::getSuccessorRegions(RegionBranchPoint point,
                                  SmallVectorImpl<RegionSuccessor> &next) {
  if (point.isParent())
    next.emplace_back(&getBody(), getBody().empty() ? Block::BlockArgListType{}
                                                     : getBody().front().getArguments());
  if (!point.isParent() || getGuard())
    next.emplace_back(getOperation()->getResults());
}
LogicalResult ScopeOp::verifyRegions() {
  if (getBody().empty() || getBody().front().getNumArguments() != 1 ||
      !getBody().front().getArgument(0).getType().isSignlessInteger(32))
    return emitOpError("requires one i32 entry argument");
  auto &entry = getBody().front();
  if (entry.empty() || !isa<YieldOp>(entry.back()))
    return emitOpError("requires my.yield");
  return success();
}
