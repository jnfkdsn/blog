"""Connect the phases. Nothing here runs a user program or invokes a toolchain."""
from toycc.frontend.source import Source
from toycc.frontend.syntax import Parser
from toycc.ir import lower
from toycc.ir.ssa_ir import Function
from toycc.transforms import construct, sealed
from toycc.transforms.optimizer import optimize
from toycc.backend.x86.machine import select
from toycc.backend.x86.allocate import allocate
from toycc.backend.x86.x86 import listing, emit


def lower_module(bodies, signatures):
    """Keep the parameter order and type information when lowering bound trees."""
    functions = {}
    for name, body in bodies.items():
        sig = signatures[name]
        params = {f"v{i}": ty for i, ty in enumerate(sig.params)}
        functions[name] = Function(lower.lower(body), params, sig.result, signatures)
    return functions


def read_module(text):
    parser = Parser(text)
    module = parser.file()
    if parser.errors:
        raise ValueError(parser.errors)
    source = Source(text)
    bodies = source.bind(module)
    return bodies, lower_module(bodies, source.signatures)


def build_ssa(functions, method="idf"):
    make = {"idf": construct.construct, "sealed": sealed.construct}[method]
    return {name: make(fn) for name, fn in functions.items()}


def compile_asm(text, **options):
    _, functions = read_module(text)
    return assembly(functions, **options)


def assembly(functions, *, method="idf", opt=False, mode="scan", registers=2,
             reorder=True, report=None):
    module = build_ssa(functions, method)
    if opt:
        module, _ = optimize(functions, module)
    parts = [".text\n.hidden toy_error\n"]
    for name, ir in module.items():
        machine = select(functions[name], ir, reorder=reorder)
        facts, home = allocate(machine, mode, registers)
        if report is not None:
            report.append(listing(name, machine, facts, home))
        parts.append(emit(name, machine, home))
    return "\n".join(parts) + '\n.section .note.GNU-stack,"",@progbits\n'
