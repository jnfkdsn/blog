#include "Advance.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
#include "MyDialect.cpp.inc"
#define GET_OP_CLASSES
#include "Advance.cpp.inc"

namespace {
struct Schema : DialectVersion {
  uint64_t revision;
};
struct Wire : BytecodeDialectInterface {
  explicit Wire(Dialect *d) : BytecodeDialectInterface(d) {}

  void writeVersion(DialectBytecodeWriter &out) const override {
    out.writeVarInt(MY_SCHEMA);
  }
  std::unique_ptr<DialectVersion>
  readVersion(DialectBytecodeReader &in) const override {
    auto schema = std::make_unique<Schema>();
    if (failed(in.readVarInt(schema->revision)))
      return nullptr;
    return schema;
  }
  LogicalResult upgradeFromVersion(Operation *root,
                                   const DialectVersion &v) const override {
    auto previous = static_cast<const Schema &>(v).revision;
    if (previous == MY_SCHEMA)
      return success();
    if (previous != 1 || MY_SCHEMA != 2)
      return root->emitError("unsupported my schema ") << previous
             << " for reader " << MY_SCHEMA;
    Builder b(root->getContext());
    auto status = root->walk([&](my::AdvanceOp op) {
      if (op->hasAttr("step")) {
        op.emitError("schema 1 must not encode a step");
        return WalkResult::interrupt();
      }
      op->setAttr("step", b.getI32IntegerAttr(1));
      return WalkResult::advance();
    });
    return failure(status.wasInterrupted());
  }
};
} // namespace

void my::MyDialect::initialize() {
  addOperations<my::AdvanceOp>();
  addInterfaces<Wire>();
}

LogicalResult my::AdvanceOp::verify() {
  auto step = getStepAttr();
  if (MY_SCHEMA == 1 && step)
    return emitOpError("schema 1 has no step");
  if (MY_SCHEMA == 2 && (!step || step.getInt() <= 0))
    return emitOpError("schema 2 requires a positive step");
  return success();
}
