#include "MyOps.h"
#include "NodeType.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
using namespace mlir;

int main() {
  MLIRContext ctx;
  ctx.getOrLoadDialect<my::MyDialect>();
  OpBuilder b(&ctx);
  auto loc = b.getUnknownLoc();
  Block block;
  auto x = block.addArgument(b.getI32Type(), loc);
  b.setInsertionPointToStart(&block);
  for (auto [lo, hi] : {std::pair{-4, 7}, {9, 7}}) {
    auto op = b.create<my::ClampOp>(loc, x, b.getI32IntegerAttr(lo),
                                    b.getI32IntegerAttr(hi));
    bool ok = succeeded(verify(op));
    llvm::outs() << "built [" << op.getLowerAttr().getInt() << ","
                 << op.getUpperAttr().getInt() << "] raw lower=" << op.getLower()
                 << " verified=" << ok << "\n";
    if (ok != (lo <= hi)) return 1;
    op.erase();
  }

  SmallVector<int64_t> shape{2, 3};
  auto tile = my::TileType::get(&ctx, shape);
  shape[1] = 5;
  auto other = my::TileType::get(&ctx, shape);
  auto back = my::TileType::get(&ctx, {2, 3});
  auto bytes = [](Type t) { return cast<my::TileInfo>(t).getPayloadBytes(); };
  llvm::outs() << "same key=" << (tile == back) << " different key="
               << (tile == other) << " payload=" << bytes(tile) << ","
               << bytes(other) << "\n";

  auto node = my::NodeType::get(&ctx, "List");
  auto alias = my::NodeType::get(&ctx, "List");
  bool first = succeeded(node.setBody(node));
  bool repeat = succeeded(alias.setBody(node));
  bool change = succeeded(alias.setBody(tile));
  llvm::outs() << "first=" << first << " repeat=" << repeat << " change="
               << change << " recursive=" << (alias.getBody() == node) << "\n";
  return !(first && repeat && !change && alias.getBody() == node &&
           tile == back && tile != other && bytes(tile) == 24 && bytes(other) == 40);
}
