#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

using namespace mlir;
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"
using namespace mlir::lesson;
#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

void LessonDialect::initialize() { addOperations<MatmulBiasOp>(); }

namespace {
struct Axis {
  Value value;
  int64_t dim;
  int64_t extent() const {
    return cast<RankedTensorType>(value.getType()).getDimSize(dim);
  }
};

struct Group {
  StringRef label;
  SmallVector<Axis, 3> axes;
};

// These groups are shared by static verification and dynamic checking.
SmallVector<Group, 3> groups(MatmulBiasOp op) {
  return {{"M", {{op.getA(), 0}, {op.getInit(), 0}}},
          {"K", {{op.getA(), 1}, {op.getB(), 0}}},
          {"N", {{op.getB(), 1}, {op.getInit(), 1}, {op.getBias(), 0}}}};
}
} // namespace

LogicalResult MatmulBiasOp::verify() {
  for (auto [i, t] : llvm::enumerate(getOperandTypes())) {
    auto tt = cast<RankedTensorType>(t);
    if (tt.getRank() != (i == 3 ? 1 : 2) ||
        !tt.getElementType().isSignlessInteger(32) || tt.getEncoding())
      return emitOpError() << "expected plain i32 matrices and a rank-1 bias";
  }
  if (getProduct().getType() != getInit().getType() ||
      getShifted().getType() != getInit().getType())
    return emitOpError("both result types must equal the init type");

  for (const Group &group : groups(*this)) {
    int64_t known = ShapedType::kDynamic;
    for (Axis axis : group.axes) {
      int64_t n = axis.extent();
      if (ShapedType::isDynamic(n)) continue;
      if (!ShapedType::isDynamic(known) && n != known)
        return emitOpError() << group.label << " mismatch: " << known << " vs " << n;
      known = n;
    }
  }
  return success();
}

namespace {
void checkShapes(MatmulBiasOp op, OpBuilder &b) {
  Location loc = op.getLoc();
  auto dim = [&](Axis a) -> Value {
    return b.createOrFold<tensor::DimOp>(loc, a.value, a.dim);
  };
  for (const Group &g : groups(op)) {
    Axis first = g.axes.front();
    for (Axis next : llvm::drop_begin(g.axes)) {
      if (!ShapedType::isDynamic(first.extent()) &&
          !ShapedType::isDynamic(next.extent())) continue;
      Value left = dim(first);
      Value right = dim(next);
      auto ok = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, left, right);
      b.create<cf::AssertOp>(loc, ok, (g.label + " mismatch").str());
    }
  }
}

void split(MatmulBiasOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  checkShapes(op, b);
  Value c = b.create<linalg::MatmulOp>(
      loc, ValueRange{op.getA(), op.getB()}, ValueRange{op.getInit()}).getResult(0);

  // The old destination element is the completed dot product, including init.
  AffineExpr i = b.getAffineDimExpr(0), j = b.getAffineDimExpr(1);
  SmallVector<AffineMap> maps = {AffineMap::get(2, 0, {j}, b.getContext()),
                                 AffineMap::get(2, 0, {i, j}, b.getContext())};
  using It = utils::IteratorType;
  auto addBias = b.create<linalg::GenericOp>(
      loc, TypeRange{c.getType()}, ValueRange{op.getBias()}, ValueRange{c},
      maps, ArrayRef<It>{It::parallel, It::parallel},
      [](OpBuilder &body, Location here, ValueRange args) {
        auto sum = body.create<arith::AddIOp>(here, args[1], args[0]);
        body.create<linalg::YieldOp>(here, sum.getResult());
      });
  op->replaceAllUsesWith(ValueRange{c, addBias.getResult(0)});
  op.erase();
}

struct Decompose : PassWrapper<Decompose, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Decompose)
  StringRef getArgument() const override { return "split-bias"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect, tensor::TensorDialect, cf::ControlFlowDialect,
             linalg::LinalgDialect>();
  }
  void runOnOperation() override {
    getOperation().walk<WalkOrder::PostOrder>([](MatmulBiasOp op) { split(op); });
  }
};

struct Inspect : PassWrapper<Inspect, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Inspect)
  StringRef getArgument() const override { return "inspect-structured"; }
  void runOnOperation() override {
    auto &os = llvm::errs();
    getOperation().walk([&](linalg::LinalgOp op) {
      auto fn = op->getParentOfType<func::FuncOp>();
      os << (fn ? fn.getSymName() : StringRef("<module>"))
         << " " << op->getName() << "\n";
      os << "  shapes -> loops " << op.getShapesToLoopsMap() << "\n";
      os << "  iterators";
      for (auto kind : op.getIteratorTypesArray())
        os << " " << utils::stringifyIteratorType(kind);
      os << "\n  bounds";
      for (int64_t n : op.getStaticLoopRanges()) {
        if (ShapedType::isDynamic(n)) os << " ?";
        else os << " " << n;
      }
      os << "\n";
      for (OpOperand &arg : op->getOpOperands()) {
        os << "  " << arg.getOperandNumber() << " "
           << op.getMatchingIndexingMap(&arg)
           << " used=" << op.payloadUsesValueFromOperand(&arg) << "\n";
      }
      os << "  contraction=" << linalg::isaContractionOpInterface(op) << "\n";
    });
    markAllAnalysesPreserved();
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<LessonDialect, arith::ArithDialect, tensor::TensorDialect,
                  linalg::LinalgDialect, func::FuncDialect, cf::ControlFlowDialect>();
  PassRegistration<Decompose>();
  PassRegistration<Inspect>();
  return failed(MlirOptMain(argc, argv, "Structured tensor experiments\n", registry));
}
