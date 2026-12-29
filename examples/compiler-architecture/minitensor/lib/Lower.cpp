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

// Walk a single fiber of the source. At rank zero visit() still calls its
// callback once, and this loop still reads the complete input vector.
static Value reduce(OpBuilder &b, Operation &op, Value src, ValueRange dst) {
  Location loc = op.getLoc();
  int64_t axis = op.getAttrOfType<IntegerAttr>("axis").getInt();
  bool keep = op.getAttrOfType<BoolAttr>("keepdims").getValue();
  bool sum = isa<mt::SumOp>(op);
  Value init = b.create<arith::ConstantFloatOp>(
      loc, sum ? APFloat(0.f) : APFloat::getInf(APFloat::IEEEsingle(), true), b.getF32Type());
  Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
  Value hi = b.create<arith::ConstantIndexOp>(
      loc, cast<MemRefType>(src.getType()).getDimSize(axis));
  Value step = b.create<arith::ConstantIndexOp>(loc, 1);
  auto loop = b.create<scf::ForOp>(loc, lo, hi, step, ValueRange{init},
      [&](OpBuilder &inner, Location at, Value t, ValueRange acc) {
        SmallVector<Value> ix(dst);
        if (keep)
          ix[axis] = t;
        else
          ix.insert(ix.begin() + axis, t);
        Value x = inner.create<memref::LoadOp>(at, src, ix);
        Value next;
        if (sum)
          next = inner.create<arith::AddFOp>(at, acc[0], x);
        else
          next = inner.create<arith::MaximumFOp>(at, acc[0], x);
        inner.create<scf::YieldOp>(at, next);
      });
  return loop.getResult(0);
}

// The input to a reshape has already been materialized in logical row order.
static SmallVector<Value> sourceIndex(OpBuilder &b, Operation &op,
                                      Value src, ValueRange dst) {
  auto type = cast<MemRefType>(src.getType());
  auto at = op.getLoc();
  auto index = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(at, n); };
  if (auto bc = dyn_cast<mt::BroadcastOp>(op)) {
    SmallVector<Value> ix;
    for (auto [i, axis] : llvm::enumerate(bc.getDims()))
      ix.push_back(type.getDimSize(i) == 1 ? index(0) : dst[axis]);
    return ix;
  }
  if (isa<mt::TransposeOp>(op))
    return {dst[1], dst[0]};
  if (!isa<mt::ReshapeOp>(op))
    return SmallVector<Value>(dst);
  if (type.getRank() == 0)
    return {};
  Value offset = dst.empty() ? index(0) : dst[0];
  if (dst.size() == 2) {
    int64_t n = cast<RankedTensorType>(op.getResult(0).getType()).getDimSize(1);
    Value row = b.create<arith::MulIOp>(at, dst[0], index(n));
    offset = b.create<arith::AddIOp>(at, row, dst[1]);
  }
  if (type.getRank() == 1)
    return {offset};
  Value n = index(type.getDimSize(1));
  Value i = b.create<arith::DivUIOp>(at, offset, n);
  Value j = b.create<arith::RemUIOp>(at, offset, n);
  return {i, j};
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
    Value src;
    if (isa<ConstantOp>(op)) {
      auto type = cast<MemRefType>(dst.getType());
      std::string name = "literal_" + std::to_string(next);
      {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPoint(kernel);
        b.create<memref::GlobalOp>(at, name, b.getStringAttr("private"), type,
                                   op.getAttr("value"), true, IntegerAttr{});
      }
      src = b.create<memref::GetGlobalOp>(at, type, name);
    } else {
      src = buffer.lookup(op.getOperand(0));
    }
    Value zero = b.create<arith::ConstantFloatOp>(at, APFloat(0.f), b.getF32Type());
    visit(b, at, cast<MemRefType>(dst.getType()).getShape(), [&](ValueRange ij) {
      Value out;
      if (isa<MatmulOp>(op)) {
        out = dot(b, at, src, buffer.lookup(op.getOperand(1)), ij, zero);
      } else if (isa<SumOp, MaxOp>(op)) {
        out = reduce(b, op, src, ij);
      } else {
        auto ix = sourceIndex(b, op, src, ij);
        Value x = b.create<memref::LoadOp>(at, src, ix);
        if (isa<ReluOp>(op)) {
          Value neg = b.create<arith::CmpFOp>(at, arith::CmpFPredicate::OLT, x, zero);
          out = b.create<arith::SelectOp>(at, neg, zero, x);
        } else if (op.getNumOperands() == 2) {
          Value rhs = buffer.lookup(op.getOperand(1));
          Value y = b.create<memref::LoadOp>(at, rhs, isa<BiasAddOp>(op) ? ij.drop_front() : ij);
          if (isa<BiasAddOp, AddOp>(op))
            out = b.create<arith::AddFOp>(at, x, y);
          else if (isa<SubOp>(op))
            out = b.create<arith::SubFOp>(at, x, y);
          else if (isa<MulOp>(op))
            out = b.create<arith::MulFOp>(at, x, y);
          else
            out = b.create<arith::DivFOp>(at, x, y);
        } else {
          assert((isa<BroadcastOp, ConstantOp, ReshapeOp, TransposeOp>(op)));
          out = x;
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
