"""A deliberately small, inference-only adapter for PyTorch 2.7 ExportedProgram."""
import ctypes as C
from time import perf_counter_ns

import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.utils import _pytree as trees

from runtime.host import Tensor
from . import Source
from .ir import Builder, Input, Result, TensorSpec

aten = torch.ops.aten


def require(ok, where, why):
    if not ok:
        raise ValueError(f"{where}: {why}")


def static(t, where):
    require(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
            and t.layout == torch.strided and not t.is_neg() and not t.is_conj(),
            where, "expected CPU strided f32 data without lazy view bits")
    dims = tuple(t.shape)
    require(all(type(d) is int for d in dims), where, "symbolic dimension")
    require(len(dims) in (1, 2), where, "this adapter accepts only vectors and matrices")
    try:
        return TensorSpec(dims).shape
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def actual(x, spec):
    require(type(x) in (torch.Tensor, torch.nn.Parameter), spec.name, "expected a plain tensor")
    require(static(x, spec.name) == spec.shape, spec.name, f"expected shape {spec.shape}")
    require(not x.requires_grad and x.is_contiguous(), spec.name, "need contiguous inference input")
    return x


def describe(values):
    # For extent one, a differing stride never contributes to an address.
    def desc(x):
        shape = tuple(x.shape)
        stride = (1,) if x.ndim == 1 else (shape[1], 1)
        return Tensor(x.data_ptr(), x.numel()*4, 1, 1, x.ndim, shape, stride)
    return (Tensor * len(values))(*(desc(x) for x in values))


class TorchAdapter:
    def __init__(self, ep, inputs):
        self.ep = ep
        self.inputs = inputs
        self.users = sum(s.kind == "user" for s in inputs)
        self.preparations = []

    def bind(self, args):
        self.preparations.clear()
        require(len(args) == self.users, "call", f"expected {self.users} positional tensors")
        values = []
        for arg in self.inputs:
            raw = args[arg.source] if arg.kind == "user" else self.ep.state_dict.get(arg.source)
            x = actual(raw, arg)
            if arg.transform == "transpose":
                start = perf_counter_ns()
                x = x.t().contiguous()
                elapsed = perf_counter_ns() - start
                shared = x.data_ptr() == raw.data_ptr()
                self.preparations.append(dict(name=arg.source, shared=shared, ns=elapsed,
                                              copied_bytes=0 if shared else x.numel()*4))
            address = x.data_ptr()
            require(address and address % C.alignment(C.c_float) == 0,
                    f"slot {len(values)} / {arg.name}", "expected an aligned f32 address")
            values.append(x)
        return values

    @staticmethod
    def restore(values):
        # Like the native wrapper, promise writable results even after leaving inference mode.
        with torch.inference_mode(False):
            return [torch.tensor(x, dtype=torch.float32, device="cpu") for x in values]

    def call(self, model, args):
        bound = self.bind(args)  # keep owners and any contiguous copies alive through the call
        with torch.inference_mode(False):
            out = [torch.empty(s, dtype=torch.float32, device="cpu") for s in model.outputs]
        status = model.run(describe(bound), len(bound), describe(out), len(out))
        if status:
            raise RuntimeError(f"mt_run_v1 returned {status}")
        return out


def container(spec, count):
    if spec.is_leaf():
        require(count == 1, "return", "expected one tensor")
        return Result("tensor")
    require(count == len(spec.children_specs) and all(c.is_leaf() for c in spec.children_specs),
            "return", "nested outputs not supported")
    if spec.type is tuple:
        return Result("tuple")
    if spec.type is dict:
        keys = tuple(spec.context)
        if len(keys) == count and all(type(k) is str for k in keys):
            return Result("dict", keys)
    raise ValueError("return: expected a tensor, flat tuple or string-keyed dict")


def imported_inputs(ep, nodes):
    specs = ep.graph_signature.input_specs
    params = [n for n in nodes if n.op == "placeholder"]
    users = sum(s.kind == InputKind.USER_INPUT for s in specs)
    # Export flattens (args, kwargs). Keep this public entrance positional.
    shape = trees.tree_structure((tuple(range(users)), {}))
    require(ep.call_spec.in_spec == shape and len(params) == len(specs),
            "call", "expected flat positional tensors only")
    bindings = {}
    position = 0
    for n, s in zip(params, specs):
        name = n.name
        require(isinstance(s.arg, TensorArgument) and s.arg.name == name, name, "non-tensor input")
        dims = static(n.meta.get("val"), name)
        if s.kind == InputKind.USER_INPUT:
            arg = Input(name, "user", position, dims)
            position += 1
        else:
            require(s.kind in (InputKind.PARAMETER, InputKind.BUFFER)
                    and s.persistent is not False and s.target in ep.state_dict,
                    name, "need a named parameter or persistent buffer")
            # Only a lifted parameter used exclusively in linear's weight position
            # may have its physical orientation changed by this binding.
            uses = [(node, k) for node in n.users for k, operand in enumerate(node.args)
                    if operand is n]
            as_weight = [node.target is aten.linear.default and k == 1 for node, k in uses]
            transpose = any(as_weight)
            if transpose:
                require(all(as_weight) and s.kind == InputKind.PARAMETER and len(dims) == 2,
                        name, "linear needs a dedicated matrix parameter")
            arg = Input(name, s.kind.name.lower(), s.target, dims,
                        "transpose" if transpose else "identity")
            actual(ep.state_dict[s.target], arg)
        bindings[n] = arg
    return sorted(bindings.items(), key=lambda item: item[1].kind != "user")


def import_graph(ep, numerics):
    require(numerics == "ordered_f32", "import", "explicit ordered_f32 re-evaluation required")
    require(isinstance(ep, torch.export.ExportedProgram), "import", "expected ExportedProgram")
    require(not ep.range_constraints, "import", "dynamic constraints unsupported")
    nodes = list(ep.graph.nodes)
    outs = ep.graph_signature.output_specs
    for s in outs:
        require(s.kind == OutputKind.USER_OUTPUT and isinstance(s.arg, TensorArgument),
                "return", f"unsupported output {s.kind.name} or non-tensor leaf")
    result = container(ep.call_spec.out_spec, len(outs))
    require(nodes[-1].op == "output" and not nodes[-1].kwargs, "return", "missing output")
    leaves, = nodes[-1].args
    require(isinstance(leaves, tuple) and len(leaves) == len(outs), "return", "unexpected arity")
    require(all(isinstance(n, torch.fx.Node) and n.name == s.arg.name for n, s in zip(leaves, outs)),
            "return", "graph/signature mismatch")
    require(len(set(leaves)) == len(leaves), "return", "repeated output aliases")
    require(all(n.op != "placeholder" for n in leaves), "return", "output aliases an input")

    pairs = imported_inputs(ep, nodes)
    builder = Builder([s for _, s in pairs])
    env = {n: value for (n, _), value in zip(pairs, builder.values)}
    for n in nodes[:-1]:
        if n.op == "placeholder":
            continue
        where = f"{n.name} / {n.target}"
        require(n.op == "call_function", where, "expected a functional ATen operation")
        op = n.target
        if op in (aten.mm.default, aten.matmul.default):
            name, arity = "mt.matmul", 2
        elif op is aten.add.Tensor:
            alpha = n.kwargs.get("alpha", 1)
            require(set(n.kwargs) <= {"alpha"} and type(alpha) in (int, float) and alpha == 1,
                    where, "expected alpha=1")
            name, arity = "add", 2
        elif op is aten.relu.default:
            name, arity = "mt.relu", 1
        elif op is aten.linear.default:
            name, arity = "linear", 3
        else:
            raise ValueError(f"{where}: unsupported overload or effect")
        require(not n.kwargs or op is aten.add.Tensor, where, "unexpected keyword argument")
        require(len(n.args) == arity and all(isinstance(a, torch.fx.Node) and a in env for a in n.args),
                where, "expected positional tensor operands")
        args = [env[a] for a in n.args]
        if name == "add":
            name = "mt.add" if args[0].shape == args[1].shape else "mt.bias_add"
        if name == "linear":
            x, w, b = args
            require(w.index < len(pairs) and pairs[w.index][1].transform == "transpose",
                    where, "linear weight must be a named parameter")
            product = builder.emit("mt.matmul", [x, w], where)
            out = builder.emit("mt.bias_add", [product, b], where)
        else:
            out = builder.emit(name, args, where)
        require(static(n.meta.get("val"), where) == out.shape, where, "translated shape differs")
        env[n] = out
    # Every accepted operator produces a fresh value. A new op needs a new alias argument.
    program = builder.finish([env[n] for n in leaves], result)
    return Source(program, TorchAdapter(ep, program.inputs))
