// Reader branch. This candidate has a silent wrong-code bug.
// Only internal, identically typed buffers can share a slot.
#include "mt/Lower.h"

using namespace mlir;
void mt::place(func::FuncOp input, Buffers &buffers) {
  DenseMap<Operation *, unsigned> position;
  unsigned i = 0;
  for (auto &op : input.front())
    position[&op] = i++;

  struct Slot {
    Value storage;
    unsigned last;
  };
  SmallVector<Slot> pool;
  unsigned index = input.getNumArguments();
  for (auto &op : input.front().without_terminator()) {
    unsigned now = position.lookup(&op), last = now;
    for (Operation *user : op.getResult(0).getUsers())
      last = std::max(last, position.lookup(user));
    Value &target = buffers.values[index++];
    auto old = llvm::find_if(pool, [&](Slot slot) {
      return slot.last < now && slot.storage.getType() == target.getType();
    });
    if (old != pool.end())
      target = old->storage;
    pool.push_back({target, last});
  }
}
