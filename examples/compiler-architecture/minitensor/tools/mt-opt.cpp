#include "mt/Lower.h"
#include "mt/Schedule.h"
#include "mt/Ops.h"
#include "llvm/Support/FileSystem.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;

static LogicalResult checkModule(ModuleOp module) {
  auto &ops = module.getBody()->getOperations();
  if (!llvm::hasSingleElement(ops) || !isa<func::FuncOp>(ops.front()) ||
      !module->getAttrs().empty())
    return module.emitError("expected one function in a plain module");
  auto f = cast<func::FuncOp>(ops.front());
  if (f.getName() != "entry" || !f.isPublic() || !llvm::hasSingleElement(f.getBody()) ||
      f.getNumResults() == 0)
    return f.emitError("expected public @entry with one block and at least one result");
  for (auto attr : f->getAttrs()) {
    auto name = attr.getName().strref();
    if (name != "sym_name" && name != "function_type" && name != "sym_visibility")
      return f.emitError("unsupported function attribute ") << name;
  }
  for (Type t : f.getArgumentTypes())
    if (!mt::supported(t))
      return f.emitError("expected positive static f32 arguments of rank 0 to 2 and representable size");
  for (auto &op : f.front()) {
    if (!isa<mt::MatmulOp, mt::BiasAddOp, mt::ReluOp, mt::RsqrtOp, mt::AddOp, mt::SubOp,
             mt::MulOp, mt::DivOp, mt::ConstantOp, mt::BroadcastOp, mt::MaxOp,
             mt::SumOp, mt::TransposeOp, mt::ReshapeOp, func::ReturnOp>(op))
      return op.emitOpError("not in the MiniTensor v1 operation set");
    // Required inherent attributes are checked by ODS and the op verifier.
    if (!op.getDiscardableAttrDictionary().empty())
      return op.emitOpError("attributes are outside the v1 language");
  }
  if (!isa<func::ReturnOp>(f.front().back()))
    return f.emitError("expected a final func.return");
  // Keep the native signature bounded, independently of the tensor extents.
  if (f.getNumArguments() + f.getNumResults() + f.front().getOperations().size() - 1 > 128)
    return f.emitError("CPU backend supports at most 128 descriptor slots");
  return success();
}

static llvm::json::Array shape(Value v) {
  llvm::json::Array dims;
  for (int64_t d : cast<RankedTensorType>(v.getType()).getShape())
    dims.push_back(d);
  return dims;
}

// A separate walk of verified SSA, independent of placement or loop generation.
static void describe(func::FuncOp f) {
  DenseMap<Value, int> ids;
  llvm::json::Array inputs, steps, returns;
  for (auto v : f.getArguments()) {
    ids.try_emplace(v, ids.size());
    inputs.push_back(shape(v));
  }
  for (auto &op : f.front().without_terminator()) {
    llvm::json::Array args;
    for (auto v : op.getOperands())
      args.push_back(ids.find(v)->second);
    auto out = op.getResult(0);
    ids.try_emplace(out, ids.size());
    llvm::json::Object step{
        {"op", op.getName().getStringRef()}, {"args", std::move(args)},
        {"shape", shape(out)}};
    if (auto bc = dyn_cast<mt::BroadcastOp>(op)) {
      llvm::json::Array axes;
      for (auto axis : bc.getDims())
        axes.push_back(axis);
      step["dims"] = std::move(axes);
    } else if (isa<mt::SumOp, mt::MaxOp>(op)) {
      step["axis"] = op.getAttrOfType<IntegerAttr>("axis").getInt();
      step["keepdims"] = op.getAttrOfType<BoolAttr>("keepdims").getValue();
    } else if (isa<mt::ConstantOp>(op)) {
      auto data = op.getAttrOfType<DenseFPElementsAttr>("value");
      llvm::json::Array bits;
      for (auto x : data.getValues<APFloat>()) {
        bits.push_back(int64_t(x.bitcastToAPInt().getZExtValue()));
        if (data.isSplat())
          break;
      }
      step["bits"] = std::move(bits);
    }
    steps.push_back(std::move(step));
  }
  for (auto v : f.front().back().getOperands())
    returns.push_back(ids.find(v)->second);
  llvm::json::Value graph(llvm::json::Object{
      {"abi", 1}, {"mode", "ordered_f32"}, {"inputs", std::move(inputs)},
      {"steps", std::move(steps)}, {"returns", std::move(returns)}});
  llvm::outs() << llvm::formatv("{0:2}", graph) << "\n";
}

int main(int argc, char **argv) {
  if (argc != 3 && !(argc == 5 && StringRef(argv[1]) == "schedule")) {
    llvm::errs() << "usage: mt-opt {verify|graph|lower} FILE.mlir\n"
                    "       mt-opt schedule FILE.mlir {fuse|tile|pack|auto} REPORT.json\n";
    return 2;
  }
  MLIRContext context;
  context.loadDialect<func::FuncDialect, mt::MTDialect>();
  auto module = parseSourceFile<ModuleOp>(argv[2], &context);
  if (!module || failed(verify(*module)) || failed(checkModule(*module)))
    return 1;
  auto f = cast<func::FuncOp>(module->getBody()->front());
  StringRef action = argv[1];
  if (action == "graph") {
    describe(f);
    return 0;
  }
  if (action == "verify") {
    module->print(llvm::outs());
  } else if (action == "lower" || (action == "schedule" && argc == 5)) {
    std::optional<mt::Schedule> plan;
    if (action == "schedule") {
      StringRef policy(argv[3]);
      if (policy != "auto" && policy != "fuse" && policy != "pack" && policy != "tile") {
        llvm::errs() << "unknown schedule policy\n";
        return 2;
      }
      plan.emplace(mt::select(f, policy));
    }
    auto loops = mt::lower(f, plan ? &*plan : nullptr);
    if (failed(verify(*loops)))
      return 1;
    if (plan) {
      std::error_code error;
      llvm::raw_fd_ostream out(argv[4], error, llvm::sys::fs::OF_None);
      if (error) {
        llvm::errs() << error.message() << "\n";
        return 1;
      }
      out << llvm::formatv("{0:2}", llvm::json::Value(std::move(plan->report))) << "\n";
      out.close();
      if (out.has_error())
        return 1;
    }
    loops->print(llvm::outs(), OpPrintingFlags().enableDebugInfo());
  } else {
    llvm::errs() << "unknown action " << action << "\n";
    return 2;
  }
  llvm::outs() << "\n";
}
