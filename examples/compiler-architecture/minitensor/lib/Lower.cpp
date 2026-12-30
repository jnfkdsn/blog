#include "mt/Lower.h"
#include "mt/Ops.h"
#include "mt/Schedule.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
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
                 Value zero, bool packed = false) {
  int64_t k = cast<MemRefType>(a.getType()).getDimSize(1);
  Value lo = b.create<arith::ConstantIndexOp>(loc, 0);
  Value hi = b.create<arith::ConstantIndexOp>(loc, k);
  Value step = b.create<arith::ConstantIndexOp>(loc, 1);
  auto loop = b.create<scf::ForOp>(loc, lo, hi, step, ValueRange{zero},
      [&](OpBuilder &inner, Location at, Value t, ValueRange carry) {
        Value x = inner.create<memref::LoadOp>(at, a, ValueRange{ij[0], t});
        auto row = packed ? ij[1] : t, col = packed ? t : ij[1];
        Value y = inner.create<memref::LoadOp>(at, w, ValueRange{row, col});
        Value p = inner.create<arith::MulFOp>(at, x, y);
        Value sum = inner.create<arith::AddFOp>(at, carry[0], p);
        inner.create<scf::YieldOp>(at, sum);
      });
  return loop.getResult(0);
}

// Four independent columns share the left load, never an accumulator.
static void tiled(OpBuilder &b, Location loc, Value a, Value w, Value zero,
                  function_ref<void(ValueRange, Value)> store) {
  int64_t m = cast<MemRefType>(a.getType()).getDimSize(0);
  auto rhs = cast<MemRefType>(w.getType());
  int64_t k = rhs.getDimSize(0), n = rhs.getDimSize(1);
  auto idx = [&](int64_t t) -> Value { return b.create<arith::ConstantIndexOp>(loc, t); };
  visit(b, loc, {m, n / 4}, [&](ValueRange ig) {
    Value start = b.create<arith::MulIOp>(loc, ig[1], idx(4));
    SmallVector<Value, 4> col;
    for (unsigned lane = 0; lane != 4; ++lane)
      col.push_back(b.create<arith::AddIOp>(loc, start, idx(lane)));
    auto loop = b.create<scf::ForOp>(loc, idx(0), idx(k), idx(1),
        ValueRange{zero, zero, zero, zero},
        [&](OpBuilder &inner, Location at, Value t, ValueRange sums) {
          Value x = inner.create<memref::LoadOp>(at, a, ValueRange{ig[0], t});
          SmallVector<Value, 4> next;
          for (auto [j, acc] : llvm::zip(col, sums)) {
            Value y = inner.create<memref::LoadOp>(at, w, ValueRange{t, j});
            Value p = inner.create<arith::MulFOp>(at, x, y);
            next.push_back(inner.create<arith::AddFOp>(at, acc, p));
          }
          inner.create<scf::YieldOp>(at, next);
        });
    for (auto [j, x] : llvm::zip(col, loop.getResults()))
      store({ig[0], j}, x);
  });
  if (n % 4)
    visit(b, loc, {m, n % 4}, [&](ValueRange ir) {
      Value j = b.create<arith::AddIOp>(loc, ir[1], idx(n - n % 4));
      store({ir[0], j}, dot(b, loc, a, w, {ir[0], j}, zero));
    });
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

static Value reciprocalRoot(OpBuilder &b, Location at, Value x) {
  Value one = b.create<arith::ConstantFloatOp>(at, APFloat(1.f), b.getF32Type());
  Value root = b.create<math::SqrtOp>(at, x);
  return b.create<arith::DivFOp>(at, one, root);
}

// For each row carry the ordered sum, then reread x for the output.
// Only a scale that escapes the region needs a separate buffer.
static void normalize(OpBuilder &b, const mt::Root &r, DenseMap<Value, Value> &buf,
                      Value dst, Value rows, Value zero, ArrayRef<int64_t> shape) {
  auto loc = r.op->getLoc();
  auto index = [&](int64_t n) -> Value { return b.create<arith::ConstantIndexOp>(loc, n); };
  Value d = b.create<memref::LoadOp>(loc, buf.lookup(r.divisor), ValueRange{});
  Value eps = b.create<memref::LoadOp>(loc, buf.lookup(r.epsilon), ValueRange{});
  Value start = index(0), end = index(shape[1]), step = index(1);
  Value data = buf.lookup(r.input);
  visit(b, loc, {shape[0]}, [&](ValueRange i) {
    auto sum = b.create<scf::ForOp>(loc, start, end, step, ValueRange{zero},
        [&](OpBuilder &inner, Location at, Value j, ValueRange acc) {
          Value x = inner.create<memref::LoadOp>(at, data, ValueRange{i[0], j});
          Value sq = inner.create<arith::MulFOp>(at, x, x);
          Value next = inner.create<arith::AddFOp>(at, acc[0], sq);
          inner.create<scf::YieldOp>(at, next);
        });
    Value q = b.create<arith::DivFOp>(loc, sum.getResult(0), d);
    Value shift = b.create<arith::AddFOp>(loc, q, eps);
    Value scale = reciprocalRoot(b, loc, shift);
    if (rows)
      b.create<memref::StoreOp>(loc, scale, rows, ValueRange{i[0], start});
    visit(b, loc, {shape[1]}, [&](ValueRange j) {
      Value x = b.create<memref::LoadOp>(loc, data, ValueRange{i[0], j[0]});
      Value g = b.create<memref::LoadOp>(loc, buf.lookup(r.gamma), j);
      Value scaled = b.create<arith::MulFOp>(loc, x, scale);
      Value y = b.create<arith::MulFOp>(loc, scaled, g);
      b.create<memref::StoreOp>(loc, y, dst, ValueRange{i[0], j[0]});
    });
  });
}

OwningOpRef<ModuleOp> mt::lower(func::FuncOp input, const Schedule *plan) {
  auto *ctx = input.getContext();
  ctx->loadDialect<math::MathDialect, arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect>();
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
  SmallVector<Root, 8> baseline;
  if (plan) {
    for (auto t : plan->scratch)
      reserve(t);
  } else {
    for (auto &op : input.front().without_terminator()) {
      reserve(op.getResult(0).getType());
      baseline.push_back(Root{&op});
    }
  }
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
  if (!plan)
    place(input, storage); // The first exercise uses the original signature.

  DenseMap<Value, Value> buffer;
  unsigned next = 0;
  for (auto v : input.getArguments())
    buffer[v] = storage.values[next++];
  for (const Root &root : (plan ? plan->roots : baseline)) {
    Operation &op = *root.op;
    auto at = op.getLoc();
    Value packed;
    if (root.pack) {
      packed = storage.values[next++];
      Value w = buffer.lookup(root.product->getOperand(1));
      visit(b, at, cast<MemRefType>(packed.getType()).getShape(), [&](ValueRange jt) {
        Value x = b.create<memref::LoadOp>(at, w, ValueRange{jt[1], jt[0]});
        b.create<memref::StoreOp>(at, x, packed, jt);
      });
    }
    Value rows;
    if (root.emitRows)
      rows = storage.values[next++];
    Value dst = storage.values[next++];
    Value zero = b.create<arith::ConstantFloatOp>(at, APFloat(0.f), b.getF32Type());
    auto shape = cast<MemRefType>(dst.getType()).getShape();
    if (root.rowRsqrt) {
      normalize(b, root, buffer, dst, rows, zero, shape);
      if (rows)
        buffer[root.rowRsqrt->getResult(0)] = rows;
      buffer[op.getResult(0)] = dst;
      continue;
    }
    if (auto *div = root.rowDiv) {
      auto *sum = div->getOperand(0).getDefiningOp();
      auto *spread = div->getOperand(1).getDefiningOp();
      Value a = buffer.lookup(op.getOperand(0));
      Value scale = buffer.lookup(spread->getOperand(0));
      Value divisor = b.create<memref::LoadOp>(div->getLoc(), scale, ValueRange{});
      Value col0 = b.create<arith::ConstantIndexOp>(at, 0);
      visit(b, at, {shape[0]}, [&](ValueRange i) {
        Value total = reduce(b, *sum, a, {i[0], col0});
        Value q = b.create<arith::DivFOp>(div->getLoc(), total, divisor);
        if (rows)
          b.create<memref::StoreOp>(div->getLoc(), q, rows, ValueRange{i[0], col0});
        visit(b, at, {shape[1]}, [&](ValueRange j) {
          Value x = b.create<memref::LoadOp>(at, a, ValueRange{i[0], j[0]});
          Value y = b.create<arith::SubFOp>(at, x, q);
          b.create<memref::StoreOp>(at, y, dst, ValueRange{i[0], j[0]});
        });
      });
      if (rows)
        buffer[div->getResult(0)] = rows;
      buffer[op.getResult(0)] = dst;
      continue;
    }
    if (root.post || root.product) {
      Operation *first = root.product ? root.product : root.post;
      Value a = buffer.lookup(first->getOperand(0));
      Value w;
      if (root.transposed)
        w = buffer.lookup(first->getOperand(1).getDefiningOp()->getOperand(0));
      else if (root.product)
        w = packed ? packed : buffer.lookup(first->getOperand(1));
      auto store = [&](ValueRange ij, Value x) {
        if (root.post) {
          Value bias = buffer.lookup(root.post->getOperand(1));
          Value y = b.create<memref::LoadOp>(root.post->getLoc(), bias, ij.drop_front());
          x = b.create<arith::AddFOp>(root.post->getLoc(), x, y);
          Value neg = b.create<arith::CmpFOp>(at, arith::CmpFPredicate::OLT, x, zero);
          x = b.create<arith::SelectOp>(at, neg, zero, x);
        }
        b.create<memref::StoreOp>(at, x, dst, ij);
      };
      if (root.tile)
        tiled(b, first->getLoc(), a, w, zero, store);
      else
        visit(b, at, shape, [&](ValueRange ij) {
          Value x;
          if (root.product)
            x = dot(b, first->getLoc(), a, w, ij, zero, root.pack || root.transposed);
          else
            x = b.create<memref::LoadOp>(at, a, ij);
          store(ij, x);
        });
      buffer[op.getResult(0)] = dst;
      continue;
    }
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
    visit(b, at, shape, [&](ValueRange ij) {
      auto load = [&](Value v, ValueRange ix) -> Value {
        auto *map = v.getDefiningOp();
        if (map && plan && plan->inlineMap.contains(map)) {
          Value tensor = buffer.lookup(map->getOperand(0));
          auto from = sourceIndex(b, *map, tensor, ix);
          return b.create<memref::LoadOp>(map->getLoc(), tensor, from);
        }
        return b.create<memref::LoadOp>(at, buffer.lookup(v), ix);
      };
      Value out;
      if (isa<MatmulOp>(op)) {
        out = dot(b, at, src, buffer.lookup(op.getOperand(1)), ij, zero);
      } else if (isa<SumOp, MaxOp>(op)) {
        out = reduce(b, op, src, ij);
      } else if (op.getNumOperands() == 2) {
        Value x = load(op.getOperand(0), ij);
        Value y = load(op.getOperand(1), isa<BiasAddOp>(op) ? ij.drop_front() : ij);
        if (isa<BiasAddOp, AddOp>(op))
          out = b.create<arith::AddFOp>(at, x, y);
        else if (isa<SubOp>(op))
          out = b.create<arith::SubFOp>(at, x, y);
        else if (isa<MulOp>(op))
          out = b.create<arith::MulFOp>(at, x, y);
        else
          out = b.create<arith::DivFOp>(at, x, y);
      } else {
        auto ix = sourceIndex(b, op, src, ij);
        Value x = b.create<memref::LoadOp>(at, src, ix);
        if (isa<RsqrtOp>(op)) {
          out = reciprocalRoot(b, at, x);
        } else if (isa<ReluOp>(op)) {
          Value neg = b.create<arith::CmpFOp>(at, arith::CmpFPredicate::OLT, x, zero);
          out = b.create<arith::SelectOp>(at, neg, zero, x);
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
