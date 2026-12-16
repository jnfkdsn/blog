"""Chapter 17. Run passes on copies, verify every boundary, optionally keep snapshots."""
from copy import deepcopy
from dataclasses import dataclass, field

from toycc.analysis.dataflow import dominance
from toycc.transforms import loop_opt
from toycc.transforms import memory_opt
from toycc.transforms import scalar
from toycc.ir.ssa_ir import verify


class Analyses:
    """One cache per function. Only the manager mutates the underlying CFG."""
    def __init__(self, ir):
        self.ir = ir
        self.cached = None

    def invalidate_cfg(self):
        self.cached = None

    def dominance(self):
        if self.cached is None:
            self.cached = dominance(self.ir.graph)
        return self.cached


ORDER = ("constants", "prune", "cse", "forward", "dse", "licm", "dce")


@dataclass
class Report:
    rounds: int = 0
    converged: bool = False
    changes: list = field(default_factory=list)


def optimize(functions, original, *, order=ORDER, budget=8, trace=None, summaries=True):
    """One round visits each pass across the module. Stop only after an unchanged round."""
    if budget < 1 or not order or set(order) - set(ORDER):
        raise ValueError("invalid budget or pass order")
    if functions.keys() != original.keys():
        raise ValueError("module mismatch")
    module = deepcopy(original)
    caches = {name: Analyses(ir) for name, ir in module.items()}
    for name, ir in module.items():
        verify(functions[name], ir)
    report = Report()
    for r in range(1, budget + 1):
        progress = False
        for step in order:
            changed = []
            readonly = (module.keys() - memory_opt.writers(module)
                        if step == "forward" and summaries else set())
            for name, ir in module.items():
                before = deepcopy(ir)
                params, cache = functions[name].params, caches[name]
                if step == "constants":
                    scalar.constants(ir, params)
                elif step == "prune":
                    scalar.prune(ir, params)
                    cache.invalidate_cfg()
                elif step == "cse":
                    scalar.cse(ir, cache.dominance()[1])
                elif step == "forward":
                    memory_opt.forward(ir, readonly)
                elif step == "dse":
                    memory_opt.dse(ir)
                elif step == "licm":
                    loop_opt.licm(ir, cache.dominance()[0])
                elif step == "dce":
                    scalar.dce(ir)
                verify(functions[name], ir)
                if before != ir:
                    changed.append(name)
            if changed:
                progress = True
                report.changes.append((r, step, changed))
            if trace is not None:
                trace.append((r, step, deepcopy(module)))
        report.rounds = r
        if not progress:
            report.converged = True
            break
    return module, report
