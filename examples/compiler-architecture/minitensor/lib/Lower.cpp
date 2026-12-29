#include "mt/Lower.h"
#include "mt/Ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

using namespace mlir;

// Build one loop per dimension. The scalar callback sees exactly the output
// coordinates. Keeping these loops separate makes the reduction order visible.
static void visit(OpBuilder &b, Location loc, ArrayRef<int64_t> shape,
                  function_ref<void(ValueRange)> body) {
  Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
  Value step = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> coords;
  OpBuilder::InsertionGuard guard(b);
  for (int64_t size : shape) {
    Value hi = b.create<arith::ConstantIndexOp>(loc, size);
    auto loop = b.create<scf::ForOp>(loc, lo, hi, step);
    coords.push_back(loop.getInductionVar());
    b.setInsertionPointToStart(loop.getBody());
  }
  body(coords);
}

static Value dot(OpBuilder &b, Location loc, Value a, Value w, ValueRange ij,
                 Value zero) {
  int64_t k = cast<MemRefType>(a.getType()).getDimSize(1);
  Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
  Value hi = b.create<arith::ConstantIndexOp>(loc, k);
  Value step = b.create<arith::ConstantIndexOp>(loc, 1);
  auto loop = b.create<scf::ForOp>(loc, lo, hi, step, ValueRange{zero},
      [&](OpBuilder &inner, Location at, Value t, ValueRange carry) {
        Value x = inner.create<memref::LoadOp>(at, a, ValueRange{ij[0], t});
        Value y = inner.create<memref::LoadOp>(at, w, ValueRange{t, ij[1]});
        Value p = inner.create<arith::MulFOp>(at, x, y);
        Value sum = inner.create<arith::AddFOp>(at, carry[0], p);
        inner.create<scf::YieldOp>(at, sum);
      });
  return loop.getResult(0);
}

OwningOpRef<ModuleOp> mt::lower(func::FuncOp input) {
  auto *ctx = input.getContext();
  ctx->loadDialect<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect>();
  OpBuilder b(ctx);
  auto loc = input.getLoc();
  OwningOpRef<ModuleOp> result(ModuleOp::create(loc));
  b.setInsertionPointToStart(result->getBody());
  SmallVector<Type> buffers;
  auto reserve = [&](Type t) {
    auto a = cast<RankedTensorType>(t);
    buffers.push_back(MemRefType::get(a.getShape(), a.getElementType()));
  };
  for (auto t : input.getArgumentTypes())
    reserve(t);
  for (auto &op : input.front().without_terminator())
    reserve(op.getResult(0).getType());
  for (auto t : input.getResultTypes())
    reserve(t);
  auto kernel = b.create<func::FuncOp>(loc, "mt_compute",
                                      b.getFunctionType(buffers, {}));
  kernel->setAttr("llvm.emit_c_interface", b.getUnitAttr());
  Block *block = kernel.addEntryBlock();
  b.setInsertionPointToStart(block);
  Buffers storage;
  auto args = block->getArguments();
  llvm::append_range(storage.values, args.drop_back(input.getNumResults()));
  llvm::append_range(storage.outputs, args.take_back(input.getNumResults()));
  place(input, storage);

  DenseMap<Value, Value> buffer;
  unsigned next = 0;
  for (auto v : input.getArguments())
    buffer[v] = storage.values[next++];
  for (auto &op : input.front().without_terminator()) {
    auto at = op.getLoc();
    Value dst = storage.values[next++];
    Value src = buffer.lookup(op.getOperand(0));
    Value zero = b.create<arith::ConstantFloatOp>(at, APFloat(0.f), b.getF32Type());
    visit(b, at, cast<MemRefType>(dst.getType()).getShape(), [&](ValueRange ij) {
      Value out;
      if (isa<MatmulOp>(op)) {
        out = dot(b, at, src, buffer.lookup(op.getOperand(1)), ij, zero);
      } else {
        Value x = b.create<memref::LoadOp>(at, src, ij);
        if (isa<BiasAddOp>(op)) {
          Value bias = b.create<memref::LoadOp>(at, buffer.lookup(op.getOperand(1)),
                                                ValueRange{ij[1]});
          out = b.create<arith::AddFOp>(at, x, bias);
        } else {
          assert(isa<ReluOp>(op));
          Value neg = b.create<arith::CmpFOp>(at, arith::CmpFPredicate::OLT, x, zero);
          out = b.create<arith::SelectOp>(at, neg, zero, x);
        }
      }
      b.create<memref::StoreOp>(at, out, dst, ij);
    });
    buffer[op.getResult(0)] = dst;
  }
  auto &ret = input.front().back();
  for (auto [v, dst] : llvm::zip(ret.getOperands(), storage.outputs)) {
    Value src = buffer.lookup(v);
    if (src == dst)
      continue;
    visit(b, ret.getLoc(), cast<MemRefType>(dst.getType()).getShape(),
          [&](ValueRange ix) {
            Value val = b.create<memref::LoadOp>(ret.getLoc(), src, ix);
            b.create<memref::StoreOp>(ret.getLoc(), val, dst, ix);
          });
  }
  b.create<func::ReturnOp>(ret.getLoc());
  return result;
}
