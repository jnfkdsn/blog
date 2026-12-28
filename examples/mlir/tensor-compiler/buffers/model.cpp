#include "MyOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

using namespace mlir;
using namespace mlir::bufferization;

namespace {
// A destructive implementation of a pure tensor operation. The framework
// supplies a private copy when the original buffer must be preserved.
struct AddOneModel : BufferizableOpInterface::ExternalModel<AddOneModel,
                                                            my::AddOneOp> {
  bool bufferizesToMemoryRead(Operation *, OpOperand &,
                              const AnalysisState &) const { return true; }
  bool bufferizesToMemoryWrite(Operation *, OpOperand &,
                               const AnalysisState &) const { return true; }

  AliasingValueList getAliasingValues(Operation *op, OpOperand &,
                                      const AnalysisState &) const {
    return {{op->getResult(0), BufferRelation::Equivalent, true}};
  }

  LogicalResult bufferize(Operation *op, RewriterBase &b,
                          const BufferizationOptions &options) const {
    auto input = cast<my::AddOneOp>(op).getInput();
    if (input.getType().getEncoding())
      return op->emitError("expected a plain tensor");
    FailureOr<Value> buf = getBuffer(b, input, options);
    if (failed(buf)) return failure();

    Location loc = op->getLoc();
    Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
    Value step = b.create<arith::ConstantIndexOp>(loc, 1);
    Value m = b.createOrFold<memref::DimOp>(loc, *buf, lo);
    Value n = b.createOrFold<memref::DimOp>(loc, *buf, step);
    Value one = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1.0));
    scf::buildLoopNest(b, loc, {lo, lo}, {m, n}, {step, step},
      [&](OpBuilder &body, Location l, ValueRange ij) {
        Value x = body.create<memref::LoadOp>(l, *buf, ij);
        Value y = body.create<arith::AddFOp>(l, x, one);
        body.create<memref::StoreOp>(l, y, *buf, ij);
      });
    replaceOpWithBufferizedValues(b, op, *buf);
    return success();
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<my::MyDialect, arith::ArithDialect, tensor::TensorDialect,
                  bufferization::BufferizationDialect, func::FuncDialect,
                  memref::MemRefDialect, scf::SCFDialect, linalg::LinalgDialect>();
  // Tiled slices in chapter 47 need bounds of induction variables and shapes.
  affine::registerValueBoundsOpInterfaceExternalModels(registry);
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  memref::registerValueBoundsOpInterfaceExternalModels(registry);
  scf::registerValueBoundsOpInterfaceExternalModels(registry);
  tensor::registerValueBoundsOpInterfaceExternalModels(registry);
  arith::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
  scf::registerBufferizableOpInterfaceExternalModels(registry);
  linalg::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  if (argc > 1 && StringRef(argv[1]) == "--no-model") {
    // Drop our own first argument before handing off to mlir-opt.
    argv[1] = argv[0];
    --argc;
    ++argv;
  } else {
    registry.addExtension(+[](MLIRContext *ctx, my::MyDialect *) {
      // Load the dialect introduced by this model before pass execution.
      ctx->getOrLoadDialect<scf::SCFDialect>();
      my::AddOneOp::attachInterface<AddOneModel>(*ctx);
    });
  }
  bufferization::registerOneShotBufferizePass();
  return failed(MlirOptMain(argc, argv, "AddOne bufferization\n", registry));
}
