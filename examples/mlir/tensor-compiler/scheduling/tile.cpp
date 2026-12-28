#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/IR/TransformTypes.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Pass/Pass.h"
using namespace mlir;

#define GET_OP_CLASSES
#include "Schedule.h.inc"
#define GET_OP_CLASSES
#include "Schedule.cpp.inc"

namespace {
// Deliberately small domain. Caller also promises valid shapes, valid loop
// arithmetic and truthful iterator declarations, as in the chapter 37 input.
bool accepts(Operation *op) {
  auto map = dyn_cast<linalg::GenericOp>(op);
  if (!map || !map.hasPureTensorSemantics() || map.getNumDpsInits() != 1 ||
      map.getNumLoops() != 2 || map.getNumParallelLoops() != 2 ||
      !map.getIndexingMapsArray().back().isIdentity() ||
      !isa<TilingInterface>(op)) return false;
  for (auto a : map.getIndexingMapsArray())
    if (!a.isProjectedPermutation()) return false;
  for (auto t : op->getOperandTypes()) {
    auto rt = dyn_cast<RankedTensorType>(t);
    if (!rt || rt.getEncoding() || !rt.getElementType().isSignlessInteger(32))
      return false;
  }
  return llvm::all_of(map.getBody()->getOperations(), [](Operation &nested) {
    return isa<arith::ConstantOp, arith::AddIOp, arith::MulIOp,
               linalg::YieldOp>(nested);
  });
}

struct Handles { Operation *local, *inner; };

FailureOr<Handles> tile(RewriterBase &rw, Operation *op, int64_t rows, int64_t cols) {
  rw.setInsertionPoint(op);
  scf::SCFTilingOptions options;
  options.setTileSizes({rw.getIndexAttr(rows), rw.getIndexAttr(cols)});
  auto t = scf::tileUsingSCF(rw, cast<TilingInterface>(op), options);
  if (failed(t) || t->loops.size() != 2 || t->tiledOps.empty() ||
      t->mergeResult.replacements.size() != 1)
    return failure();
  rw.replaceOp(op, t->mergeResult.replacements);
  return Handles{t->tiledOps.back(), t->loops.back().getOperation()};
}

struct Direct : PassWrapper<Direct, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Direct)
  StringRef getArgument() const final { return "course-direct"; }
  StringRef getDescription() const final { return "Tile the course maps directly"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<affine::AffineDialect, arith::ArithDialect, scf::SCFDialect,
             tensor::TensorDialect>();
  }
  void runOnOperation() override {
    SmallVector<Operation *> maps;
    getOperation().walk([&](linalg::GenericOp op) { maps.push_back(op); });
    if (maps.empty() || !llvm::all_of(maps, accepts)) {
      getOperation().emitError("expected one or more supported maps");
      return signalPassFailure();
    }
    IRRewriter rw(&getContext());
    for (auto *op : maps)
      if (failed(tile(rw, op, 2, 3))) return signalPassFailure();
  }
};

struct Extension : transform::TransformDialectExtension<Extension> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(Extension)
  using Base::Base;
  void init() {
    declareGeneratedDialect<affine::AffineDialect>();
    declareGeneratedDialect<arith::ArithDialect>();
    declareGeneratedDialect<scf::SCFDialect>();
    declareGeneratedDialect<tensor::TensorDialect>();
    registerTransformOps<transform::CourseTileMapOp>();
  }
};
} // namespace

void registerScheduling(DialectRegistry &r) {
  r.addExtensions<Extension>();
  PassRegistration<Direct>();
}

DiagnosedSilenceableFailure transform::CourseTileMapOp::apply(
    TransformRewriter &rw, TransformResults &results, TransformState &state) {
  auto targets = state.getPayloadOps(getTarget());
  if (!llvm::hasSingleElement(targets))
    return emitSilenceableError() << "expected exactly one target";
  Operation *op = *targets.begin();
  int64_t rows = getRowsAttr().getInt(), cols = getColsAttr().getInt();
  if (rows <= 0 || cols <= 0 || !accepts(op))
    return emitSilenceableError() << "expected positive tiles and a supported integer map";
  auto h = tile(rw, op, rows, cols);
  if (failed(h)) return emitDefiniteFailure() << "tiling did not produce two loops";
  results.set(cast<OpResult>(getLocal()), {h->local});
  results.set(cast<OpResult>(getInner()), {h->inner});
  return DiagnosedSilenceableFailure::success();
}

void transform::CourseTileMapOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  consumesHandle(getTargetMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}
