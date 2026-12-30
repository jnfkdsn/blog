"""Public entry points. The interpreter and the file-based path do not import torch."""
from dataclasses import dataclass
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory

from mtc import ROOT, compile_file
from reference.scalar import interpret
from runtime.host import Model
from .ir import (Builder, Input, Result, TensorSpec, Value, active, bias_add,
                 broadcast_in_dim, constant, matmul, reduce_max, reduce_sum, relu, rsqrt,
                 reshape, transpose)


@dataclass(frozen=True)
class Function:
    body: object


def function(body):
    return Function(body)


@dataclass(frozen=True)
class Source:
    program: object
    adapter: object = None

    def flatten(self, *args):
        """Produce a replayable list of MT inputs, including all bound state."""
        if self.adapter is None:
            return list(args)
        return [v.tolist() for v in self.adapter.bind(args)]

    def reference(self, *args):
        result = interpret(self.program.graph, self.flatten(*args))
        if self.adapter is not None:
            result = self.adapter.restore(result)
        return self.program.result.wrap(result)


def trace(fn, inputs):
    if not isinstance(fn, Function):
        raise TypeError("use @mt.function")
    params = list(inspect.signature(fn.body).parameters.values())
    if not isinstance(inputs, (tuple, list)) or len(inputs) != len(params):
        raise ValueError("supply a spec for each positional argument")
    for arg, spec in zip(params, inputs):
        if (arg.kind not in (arg.POSITIONAL_ONLY, arg.POSITIONAL_OR_KEYWORD)
                or arg.default is not arg.empty or not isinstance(spec, TensorSpec)):
            raise TypeError("expected positional tensor arguments and TensorSpec")
    builder = Builder([Input(p.name, "user", i, spec.shape)
                       for i, (p, spec) in enumerate(zip(params, inputs))])
    token = active.set(builder)
    try:
        y = fn.body(*builder.values)
        if isinstance(y, Value):
            values, result = [y], Result("tensor")
        elif type(y) is tuple:
            values, result = y, Result("tuple")
        elif type(y) is dict and all(type(k) is str for k in y):
            values, result = y.values(), Result("dict", tuple(y))
        else:
            raise TypeError("expected a tensor, a flat tuple or a string-keyed dict")
        return Source(builder.finish(values, result))
    finally:
        active.reset(token)
        builder.closed = True


def from_export(ep, *, numerics):
    from .export import import_graph
    return import_graph(ep, numerics)


class Executable:
    def __init__(self, source, library):
        if library.graph != source.program.graph:
            raise ValueError("wrong graph, return order or numerical mode for this wrapper")
        self.source = source
        self.library = library

    def __call__(self, *args):
        if self.source.adapter is None:
            out = self.library.invoke(self.library.bind(args))
            values = [b.read() for b in out]
        else:
            values = self.source.adapter.call(self.library, args)
        return self.source.program.result.wrap(values)


def attach(source, library):
    """Use the same native program with another checked binding and result schema."""
    return Executable(source, Model(library))


def compile(fn, *, inputs=None, output, tool=ROOT/"runs/build/mt-opt", target="cpu", opt="off"):
    if isinstance(fn, Function):
        fn = trace(fn, inputs)
    elif not isinstance(fn, Source) or inputs is not None:
        raise TypeError("provide a traced source or @mt.function with input specs")
    output = Path(output)
    if target != "cpu":
        from targets.build import deploy
        return deploy(fn, output, tool, target, opt)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "entry.mlir"
        path.write_text(fn.program.mlir)
        compile_file(path, output, tool, program=fn.program, opt=opt)
    return attach(fn, output / "model.so")
