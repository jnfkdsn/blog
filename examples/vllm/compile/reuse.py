"""Optional second cold build to count early returns inside the compiler."""
import argparse
import inspect
import json
from pathlib import Path
import sys

from run import BASE, main


def install(records):
    from vllm.compilation.backends import CompilerManager, StopCompiling
    from vllm.compilation.compiler_interface import InductorStandaloneAdaptor

    compile_piece = CompilerManager.compile
    call = InductorStandaloneAdaptor.compile
    signature = inspect.signature(compile_piece)
    objects = []

    def count(self, *args, **kw):
        try:
            return call(self, *args, **kw)
        except StopCompiling:
            records[-1]["early"] = True
            raise  # The original manager still handles this signal.

    def observe(self, *args, **kw):
        bound = signature.bind(self, *args, **kw)
        bound.apply_defaults()
        record = dict(index=bound.arguments["graph_index"], early=False)
        records.append(record)
        entry = compile_piece(self, *args, **kw)
        if not any(entry is other for other in objects):
            objects.append(entry)
        record["object"] = next(i for i, other in enumerate(objects) if other is entry)
        return entry

    CompilerManager.compile = observe
    InductorStandaloneAdaptor.compile = count


def inspect_reuse(root, model):
    records = []
    sys.argv = [sys.argv[0], "heads", str(model), "--root", str(root)]
    main(lambda: install(records))
    d = json.loads((root / "heads/run.json").read_text())
    assert len(records) == d["counters"]["num_inductor_compiles"]
    out = dict(calls=records, passes=d["passes"], counters=d["counters"])
    (root / "reuse.json").write_text(json.dumps(out, indent=2) + "\n")
    print("manager", len(records), "early", sum(x["early"] for x in records),
          "objects", len({r["object"] for r in records}), "matches", d["passes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--root", type=Path, default=BASE / "runs/reuse")
    a = p.parse_args()
    inspect_reuse(a.root.resolve(), a.model)
