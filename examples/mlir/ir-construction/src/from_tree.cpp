// Input: JSON produced by unit.py from the checked trees in traditional/toycc.
// Declarations are identified by number. A local scalar never escapes by address.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <functional>
#include <map>
#include <stdexcept>
using namespace mlir;

namespace {
struct Node {
  std::string op, ty;
  int line, number; // declaration ID, or literal for const
  std::vector<Node> args, yes, no;
};

bool fromJSON(const llvm::json::Value &v, Node &n, llvm::json::Path p) {
  llvm::json::ObjectMapper m(v, p);
  return m && m.map("op", n.op) && m.map("ty", n.ty) &&
         m.map("line", n.line) && m.map("number", n.number) &&
         m.map("args", n.args) && m.map("yes", n.yes) && m.map("no", n.no);
}

using Code = ArrayRef<Node>;
using Env = std::map<int, Value>;
using IDs = SmallVector<int>;
struct Open {
  Block *block;
  Env env;
};

bool hasReturn(Code code) {
  return llvm::any_of(code, [](const Node &n) {
    return n.op == "return" || hasReturn(n.yes) || hasReturn(n.no);
  });
}

// Conservative: both arms needed, and a while can run zero times.
bool fallsThrough(Code code) {
  for (const Node &n : code)
    if (n.op == "return" ||
        (n.op == "if" && !fallsThrough(n.yes) && !fallsThrough(n.no)))
      return false;
  return true;
}

bool writes(const Node &n, int d) {
  auto inChild = [d](const Node &child) { return writes(child, d); };
  return (n.op == "write" && n.number == d) ||
         llvm::any_of(n.yes, inChild) || llvm::any_of(n.no, inChild);
}

IDs updated(const Node &n, const Env &outer) {
  IDs ids;
  for (auto [d, v] : outer)
    if (writes(n, d))
      ids.push_back(d);
  return ids;
}

SmallVector<Value> values(const IDs &ids, const Env &env) {
  SmallVector<Value> result;
  for (int d : ids)
    result.push_back(env.at(d));
  return result;
}

void bindValues(Env &env, const IDs &ids, ValueRange vs) {
  for (auto [d, v] : llvm::zip_equal(ids, vs))
    env[d] = v;
}

// Preserve updates of outer declarations, drop local declarations.
Env leave(Env outer, const Env &inner) {
  for (auto &[d, v] : outer)
    v = inner.at(d);
  return outer;
}

struct Generator {
  OpBuilder &b;
  func::FuncOp fn;
  StringRef file;

  Location at(const Node &n) {
    return FileLineColLoc::get(b.getContext(), file, n.line, 1);
  }

  Value expr(const Node &n, const Env &env) {
    auto loc = at(n);
    if (n.op == "read")
      return env.at(n.number);
    if (n.op == "const")
      return b.create<arith::ConstantIntOp>(loc, n.number, n.ty == "bool" ? 1 : 32);
    Value a = expr(n.args.at(0), env);
    if (n.op == "outside")
      return b.create<func::CallOp>(loc, "outside", TypeRange{b.getI32Type()},
                                    ValueRange{a}).getResult(0);
    // Emit the left operand before the right, even for two calls.
    Value rhs = expr(n.args.at(1), env);
    if (n.op == "+")
      return b.create<arith::AddIOp>(loc, a, rhs);
    if (n.op == "<" || n.op == ">")
      return b.create<arith::CmpIOp>(loc, n.op == "<" ? arith::CmpIPredicate::slt
                                                     : arith::CmpIPredicate::sgt,
                                     a, rhs);
    throw std::runtime_error("unsupported expression: " + n.op);
  }

  void simple(const Node &n, Env &env) {
    if (n.op != "write" && n.op != "discard")
      throw std::runtime_error("unsupported statement: " + n.op);
    Value v = expr(n.args.at(0), env);
    if (n.op == "write")
      env[n.number] = v;
  }

  // Part 1. Each successful fallthrough returns one open block.
  Open sequence(Code code, Block *block, Env env) {
    Env outer = env;
    for (const Node &n : code) {
      b.setInsertionPointToEnd(block);
      if (n.op == "return") {
        Value v = expr(n.args.at(0), env);
        b.create<func::ReturnOp>(at(n), v);
        return {nullptr, {}};
      }
      if (n.op == "if" || n.op == "while") {
        Open next = n.op == "if" ? branch(n, env) : loop(n, env);
        if (!next.block)
          return next;
        block = next.block;
        env = next.env;
      } else {
        simple(n, env);
      }
    }
    return {block, leave(outer, env)};
  }

  Open branch(const Node &n, Env env) {
    auto loc = at(n);
    Value c = expr(n.args.at(0), env);
    Block *left = fn.addBlock(), *right = fn.addBlock();
    b.create<cf::CondBranchOp>(loc, c, left, right);
    Open p = sequence(n.yes, left, env);
    Open q = sequence(n.no, right, env);
    if (!p.block) return q;
    if (!q.block) return p;

    Block *join = fn.addBlock();
    SmallVector<Value> a, z;
    for (auto &[d, v] : env) {
      Value x = p.env.at(d), y = q.env.at(d);
      if (x == y) {
        v = x;
      } else {
        a.push_back(x);
        z.push_back(y);
        v = join->addArgument(x.getType(), loc);
      }
    }
    b.setInsertionPointToEnd(p.block);
    b.create<cf::BranchOp>(loc, join, a);
    b.setInsertionPointToEnd(q.block);
    b.create<cf::BranchOp>(loc, join, z);
    return {join, env};
  }

  Open loop(const Node &n, Env env) {
    auto loc = at(n);
    IDs ids = updated(n, env);
    Block *head = fn.addBlock(), *body = fn.addBlock(), *exit = fn.addBlock();
    b.create<cf::BranchOp>(loc, head, values(ids, env));
    for (int d : ids)
      env[d] = head->addArgument(env.at(d).getType(), loc);
    b.setInsertionPointToEnd(head);
    Value test = expr(n.args.at(0), env);
    b.create<cf::CondBranchOp>(loc, test, body, exit);
    Open end = sequence(n.yes, body, env);
    b.setInsertionPointToEnd(end.block);
    b.create<cf::BranchOp>(loc, head, values(ids, end.env));
    return {exit, env};
  }

  // Part 2. Structured statements with no function return inside them.
  void update(const Node &n, Env &env) {
    if (n.op != "if" && n.op != "while")
      return simple(n, env);
    auto loc = at(n);
    IDs ids = updated(n, env);
    auto init = values(ids, env);
    TypeRange types = ValueRange(init).getTypes();
    if (n.op == "if") {
      Value cond = expr(n.args.at(0), env);
      auto pick = b.create<scf::IfOp>(loc, types, cond, true);
      auto arm = [&](Block *block, Code code) {
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(block);
        Env local = env;
        for (const Node &s : code)
          update(s, local);
        // With no results the builder has supplied the empty yield.
        if (!ids.empty())
          b.create<scf::YieldOp>(loc, values(ids, local));
      };
      arm(pick.thenBlock(), n.yes);
      arm(pick.elseBlock(), n.no);
      bindValues(env, ids, pick.getResults());
    } else {
      auto before = [&](OpBuilder &, Location, ValueRange args) {
        Env local = env;
        bindValues(local, ids, args);
        Value test = expr(n.args.at(0), local);
        b.create<scf::ConditionOp>(loc, test, args);
      };
      auto after = [&](OpBuilder &, Location, ValueRange args) {
        Env local = env;
        bindValues(local, ids, args);
        for (const Node &s : n.yes)
          update(s, local);
        b.create<scf::YieldOp>(loc, values(ids, local));
      };
      auto op = b.create<scf::WhileOp>(loc, types, init, before, after);
      bindValues(env, ids, op.getResults());
    }
  }

  // A branch with a possible return must produce the whole function result.
  // The callback emits the suffix only on paths that reach the end of the arm.
  using Resume = std::function<Value(const Env &)>;
  Value finish(Code code, Env env, const Resume &resume) {
    while (!code.empty()) {
      const Node &n = code.front();
      code = code.drop_front();
      if (n.op == "return")
        return expr(n.args.at(0), env);
      if (n.op == "if" && (hasReturn(n.yes) || hasReturn(n.no))) {
        Value c = expr(n.args.at(0), env);
        auto pick = b.create<scf::IfOp>(at(n), TypeRange{b.getI32Type()}, c, true);
        auto rest = [&](const Env &out) {
          return finish(code, leave(env, out), resume);
        };
        auto arm = [&](Block *block, Code side) {
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(block);
          Value v = finish(side, env, rest);
          b.create<scf::YieldOp>(at(n), v);
        };
        arm(pick.thenBlock(), n.yes);
        arm(pick.elseBlock(), n.no);
        return pick.getResult(0);
      }
      update(n, env);
    }
    return resume(env);
  }

  void build(Code code, bool structured) {
    if (fallsThrough(code))
      throw std::runtime_error(file.str() + ": missing return on a fallthrough path");
    Block *entry = fn.addEntryBlock();
    Env env{{0, entry->getArgument(0)}, {1, entry->getArgument(1)}};
    if (!structured) {
      if (sequence(code, entry, env).block)
        throw std::runtime_error("unexpected open block");
      return;
    }
    b.setInsertionPointToEnd(entry);
    Value result = finish(code, env, [](const Env &) -> Value {
      throw std::runtime_error("unexpected fallthrough");
    });
    b.create<func::ReturnOp>(fn.getLoc(), result);
  }
};

void checkSubset(Code code) {
  for (const Node &n : code) {
    if (n.op == "while" && hasReturn(n.yes))
      throw std::runtime_error("line " + std::to_string(n.line) + ": return in loop");
    checkSubset(n.yes);
    checkSubset(n.no);
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3 || (StringRef(argv[1]) != "cf" && StringRef(argv[1]) != "scf"))
    return 2;
  auto input = llvm::MemoryBuffer::getSTDIN();
  if (!input)
    return 1;
  auto trees = llvm::json::parse<std::map<std::string, std::vector<Node>>>(
      (*input)->getBuffer());
  if (!trees) {
    llvm::errs() << llvm::toString(trees.takeError()) << "\n";
    return 1;
  }
  MLIRContext ctx;
  ctx.loadDialect<func::FuncDialect, arith::ArithDialect,
                  cf::ControlFlowDialect, scf::SCFDialect>();
  OpBuilder b(&ctx);
  auto loc = b.getUnknownLoc();
  OwningOpRef<ModuleOp> mod = ModuleOp::create(loc);
  b.setInsertionPointToEnd(mod->getBody());
  Type i32 = b.getI32Type();
  auto external = b.create<func::FuncOp>(loc, "outside", b.getFunctionType({i32}, {i32}));
  external.setPrivate();
  try {
    for (const auto &[name, code] : *trees) {
      checkSubset(code);
      b.setInsertionPointToEnd(mod->getBody());
      auto sig = b.getFunctionType({b.getI1Type(), i32}, {i32});
      auto fn = b.create<func::FuncOp>(loc, name, sig);
      Generator{b, fn, name}.build(code, StringRef(argv[1]) == "scf");
    }
  } catch (const std::exception &e) {
    llvm::errs() << e.what() << "\n";
    return 1;
  }
  if (failed(verify(*mod)))
    return 1;
  OpPrintingFlags flags;
  if (argc == 3 && StringRef(argv[2]) == "--locations")
    flags.enableDebugInfo();
  mod->print(llvm::outs(), flags);
  llvm::outs() << "\n";
}
