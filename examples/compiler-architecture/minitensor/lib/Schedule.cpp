#include "mt/Schedule.h"
#include "mt/Ops.h"

using namespace mlir;

static RankedTensorType typeOf(Value value) {
  return cast<RankedTensorType>(value.getType());
}

mt::Schedule mt::select(func::FuncOp input, StringRef policy) {
  Schedule result;
  DenseMap<Value, unsigned> id, reads, returns;
  for (auto x : input.getArguments())
    id.try_emplace(x, id.size());
  for (auto &op : input.front().without_terminator())
    id.try_emplace(op.getResult(0), id.size());

  // Count *edges*, including duplicate operands. A dead user need not prevent
  // fusion. No other part of the compiler may reuse counts for a different IR.
  for (auto x : input.front().back().getOperands())
    ++returns[x];
  auto needed = [&](Value v) { return reads.lookup(v) || returns.lookup(v); };
  for (auto &op : llvm::reverse(input.front().without_terminator()))
    if (needed(op.getResult(0)))
      for (auto x : op.getOperands())
        ++reads[x];
  auto exclusive = [&](Value v) {
    return reads.lookup(v) == 1 && !returns.lookup(v);
  };
  llvm::json::Array facts, regions, decisions, scratch;
  DenseSet<Operation *> absorbed, rowResults;
  // x - broadcast(sum(x, axis=1, keepdims)/broadcast(scalar)).
  // The actual divisor remains an input to the region, even if it looks
  // like the width. The quotient can escape through the final return only.
  auto matchRow = [&](Root &r) {
    auto *sub = r.op;
    if (policy != "auto" || !isa<SubOp>(sub) ||
        typeOf(sub->getOperand(0)).getRank() != 2)
      return false;
    auto spread = sub->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!spread || !exclusive(sub->getOperand(1)) ||
        spread.getDims() != ArrayRef<int64_t>({0, 1}))
      return false;
    Value q = spread->getOperand(0);
    auto div = q.getDefiningOp<DivOp>();
    if (!div || reads.lookup(q) != 1)
      return false;
    auto sum = div->getOperand(0).getDefiningOp<SumOp>();
    auto scale = div->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!sum || !scale || !exclusive(div->getOperand(0)) ||
        !exclusive(div->getOperand(1)) || typeOf(scale->getOperand(0)).getRank() ||
        sum->getOperand(0) != sub->getOperand(0) ||
        sum->getAttrOfType<IntegerAttr>("axis").getInt() != 1 ||
        !sum->getAttrOfType<BoolAttr>("keepdims").getValue())
      return false;
    r.rowDiv = div;
    r.emitRows = returns.lookup(q) != 0;
    if (r.emitRows)
      rowResults.insert(div);
    absorbed.insert(div);
    absorbed.insert(sum);
    for (Operation *op : {spread.getOperation(), scale.getOperation()}) {
      result.inlineMap.insert(op);
      absorbed.insert(op);
    }
    return true;
  };
  // Match ((x * broadcast(rsqrt(sum(x*x)/d + e))) * broadcast(g)).
  // Validate the entire region before changing the schedule. Values returned
  // by the graph cannot disappear, even if they have just one internal user.
  auto matchNorm = [&](Root &r) {
    if (policy != "auto" || !isa<MulOp>(r.op))
      return false;
    auto outer = r.op;
    auto inner = outer->getOperand(0).getDefiningOp<MulOp>();
    auto weights = outer->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!inner || !weights || weights.getDims() != ArrayRef<int64_t>({1}))
      return false;
    auto x = inner->getOperand(0);
    auto spread = inner->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!spread || spread.getDims() != ArrayRef<int64_t>({0, 1}) ||
        typeOf(weights->getOperand(0)).getDimSize(0) != typeOf(x).getDimSize(1))
      return false;
    auto inv = spread->getOperand(0).getDefiningOp<RsqrtOp>();
    if (!inv || reads.lookup(inv->getResult(0)) != 1)
      return false;
    auto add = inv->getOperand(0).getDefiningOp<AddOp>();
    if (!add)
      return false;
    auto div = add->getOperand(0).getDefiningOp<DivOp>();
    auto eps = add->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!div || !eps || typeOf(eps->getOperand(0)).getRank())
      return false;
    auto sum = div->getOperand(0).getDefiningOp<SumOp>();
    auto denom = div->getOperand(1).getDefiningOp<BroadcastOp>();
    if (!sum || !denom || typeOf(denom->getOperand(0)).getRank() ||
        sum->getAttrOfType<IntegerAttr>("axis").getInt() != 1 ||
        !sum->getAttrOfType<BoolAttr>("keepdims").getValue())
      return false;
    auto square = sum->getOperand(0).getDefiningOp<MulOp>();
    if (!square || square->getOperand(0) != x || square->getOperand(1) != x)
      return false;
    Operation *parts[] = {inner, weights, spread, add, div, eps, sum, denom, square};
    for (auto *p : parts)
      if (!exclusive(p->getResult(0)))
        return false;
    for (auto *p : parts) {
      absorbed.insert(p);
      if (isa<BroadcastOp>(p))
        result.inlineMap.insert(p);
    }
    r.rowRsqrt = inv;
    r.input = x;
    r.divisor = denom->getOperand(0);
    r.epsilon = eps->getOperand(0);
    r.gamma = weights->getOperand(0);
    r.emitRows = returns.lookup(inv->getResult(0)) != 0;
    if (r.emitRows)
      rowResults.insert(inv);
    absorbed.insert(inv);
    return true;
  };
  SmallVector<Root, 8> reverseRoots;
  for (auto &op : llvm::reverse(input.front().without_terminator())) {
    Value v = op.getResult(0);
    if (!needed(v) || absorbed.contains(&op))
      continue;
    Root root{&op};
    if (isa<ReluOp>(op)) {
      auto bias = op.getOperand(0).getDefiningOp<BiasAddOp>();
      if (bias) {
        auto x = bias->getOperand(0);
        auto mul = x.getDefiningOp<MatmulOp>();
        StringRef choice;
        if (!exclusive(bias->getResult(0))) {
          choice = "keep: bias has another use";
        } else {
          root.post = bias;
          absorbed.insert(bias);
          if (mul && exclusive(x)) {
            root.product = mul;
            absorbed.insert(mul);
            choice = "product+post";
          } else {
            choice = mul ? "post: product has another use" : "post";
          }
        }
        decisions.push_back(llvm::json::Object{{"relu", id.lookup(v)}, {"choice", choice}});
      }
    } else if (isa<MatmulOp>(op)) {
      root.product = &op;
    } else if (isa<AddOp, SubOp, MulOp, DivOp>(op) &&
               !matchRow(root) && !matchNorm(root)) {
      for (auto x : op.getOperands())
        if (auto bc = x.getDefiningOp<BroadcastOp>(); bc && exclusive(x)) {
          absorbed.insert(bc);
          result.inlineMap.insert(bc);
        }
    }
    if (root.product && policy == "auto") {
      Value rhs = root.product->getOperand(1);
      if (auto t = rhs.getDefiningOp<TransposeOp>(); t && exclusive(rhs)) {
        absorbed.insert(t);
        result.inlineMap.insert(t);
        root.transposed = true;
      }
    }
    reverseRoots.push_back(root);
  }
  for (auto &op : input.front().without_terminator()) {
    Value v = op.getResult(0);
    facts.push_back(llvm::json::Object{
        {"value", id.lookup(v)}, {"live_reads", reads.lookup(v)},
        {"returns", returns.lookup(v)}, {"state", !needed(v) ? "dead" :
          result.inlineMap.contains(&op) ? "index" :
          rowResults.contains(&op) ? "row-output" :
          absorbed.contains(&op) ? "fused" : "stored"}});
  }

  // The descriptor limit includes both caller-owned ends of the signature.
  unsigned slots = input.getNumArguments() + input.getNumResults() +
                   reverseRoots.size() + rowResults.size();
  auto reserve = [&](RankedTensorType tensor) {
    result.scratch.push_back(tensor);
    llvm::json::Array shape;
    for (auto dim : tensor.getShape())
      shape.push_back(dim);
    scratch.push_back(std::move(shape));
  };
  for (Root r : llvm::reverse(reverseRoots)) {
    Value v = r.op->getResult(0);
    llvm::json::Object region{{"value", id.lookup(v)}};
    if (r.rowRsqrt) {
      Value scale = r.rowRsqrt->getResult(0);
      region["row_rsqrt"] = id.lookup(scale);
      region["emit_rows"] = r.emitRows;
      if (r.emitRows)
        reserve(typeOf(scale));
    }
    if (r.rowDiv) {
      Value q = r.rowDiv->getResult(0);
      region["row_div"] = id.lookup(q);
      region["emit_rows"] = r.emitRows;
      if (r.emitRows)
        reserve(typeOf(q));
    }
    if (r.post)
      region["bias"] = id.lookup(r.post->getResult(0));
    if (auto *prod = r.product) {
      auto w = typeOf(prod->getOperand(1));
      int64_t m = typeOf(v).getDimSize(0), k = w.getDimSize(0), n = w.getDimSize(1);
      // Proxy units per multiply. Read bursts are an assumption, not timing.
      double plain = k == 1 || n == 1 ? 2.0 : 3.0;
      double packed = 2.0 + 2.0 / m;
      double tile = (5.0 * (n / 4) + plain * (n % 4)) / n;
      StringRef block = slots >= 128 ? "descriptor limit" :
                        n == 1 || k == 1 ? "no strided traversal" : "";
      bool choose = policy == "auto" && !r.transposed;
      r.tile = n >= 4 && (policy == "tile" || (choose && tile < plain));
      r.pack = block.empty() && (policy == "pack" ||
                        (choose && packed < (r.tile ? tile : plain)));
      if (r.pack) {
        r.tile = false;
        ++slots;
        reserve(RankedTensorType::get({n, k}, w.getElementType()));
      }
      region["product"] = id.lookup(prod->getResult(0));
      region["schedule"] = r.transposed ? "prepacked" :
                           r.tile ? "tile4" : r.pack ? "pack" : "scalar";
      if (r.transposed)
        region["rhs"] = id.lookup(prod->getOperand(1).getDefiningOp()->getOperand(0));
      region["plain_cost"] = plain;
      if (block.empty())
        region["pack_cost"] = packed;
      else
        region["pack_reject"] = block;
      if (n >= 4)
        region["tile_cost"] = tile;
      else
        region["tile_reject"] = "no full group";
    }
    reserve(typeOf(v));
    result.roots.push_back(r);
    regions.push_back(std::move(region));
  }
  result.report["policy"] = policy;
  result.report["facts"] = std::move(facts);
  result.report["matches"] = std::move(decisions);
  result.report["regions"] = std::move(regions);
  result.report["scratch"] = std::move(scratch);
  return result;
}
