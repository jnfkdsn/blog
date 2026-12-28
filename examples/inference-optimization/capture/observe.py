"""Report backend deliveries and invocations independently (PyTorch 2.9.0)."""
import dis
import json
import os
from pathlib import Path
import re
import sys
import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list


def save(name, result):
    folder = Path(os.environ.get("RUN_DIR", "runs/capture"))
    folder.mkdir(exist_ok=True, parents=True)
    data = {"python": sys.version.split()[0], "torch": torch.__version__,
            "commit": torch.version.git_version, "data": result}
    with (folder / (name + ".json")).open("x", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


class Trace:
    """A deliberately transparent backend. No generation of machine code."""
    def __init__(self):
        self.graphs = []
        self.calls = []

    def backend(self, gm, examples):
        idx = len(self.graphs) + 1
        code = {name or "root": mod.code.strip()
                for name, mod in gm.named_modules() if isinstance(mod, torch.fx.GraphModule)}
        self.graphs.append(dict(fx=code, names=[n.name for n in gm.graph.nodes]))

        def run(*flat):
            self.calls.append(idx)
            return gm.forward(*flat)
        return run

    def invoke(self, fn, *args):
        before = len(self.graphs)
        runs = len(self.calls)
        result = fn(*args)
        return result, dict(new=list(range(before+1, len(self.graphs)+1)), run=self.calls[runs:])


def snapshot(fn, *, terms=(), bytecode=False):
    """Private diagnostic interface. Keep selected checks, not process addresses or paths."""
    entries = []
    for entry in _debug_get_cache_entry_list(fn):
        lines = str(entry.guard_manager).splitlines()
        checks = []
        for line in lines:
            guard = line.split("  #")[0].strip().lstrip(" |+-")
            if ": " in guard and any(t in guard for t in terms):
                checks.append(re.sub(r"0x[0-9a-fA-F]+", "<addr>", guard))
        d = dict(compile_id=str(entry.compile_id), checks=checks)
        if bytecode:
            d["code"] = [[op.offset, op.opname, op.argrepr]
                         for op in dis.get_instructions(entry.code)]
        entries.append(d)
    return entries


def compare(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return dict(changed=(x != y).sum().item(), max_abs=(x.float()-y.float()).abs().max().item())
