"""Try only two edits: delete a top-level function, or bypass one add-zero."""
from pathlib import Path
from mlir import ir
from interesting import interesting


def candidates(text):
    m = ir.Module.parse(text)
    for i, f in enumerate(m.body.operations):
        name = ir.StringAttr(f.attributes["sym_name"]).value
        clone = ir.Module.parse(text)
        clone.body.operations[i].operation.erase()
        yield "drop @" + name, str(clone)

        block = f.regions[0].blocks[0]
        for j, op in enumerate(block.operations):
            if op.operation.name != "arith.addi":
                continue
            rhs = op.operands[1].owner
            if not (isinstance(rhs, ir.Operation) and rhs.name == "arith.constant"
                    and ir.IntegerAttr(rhs.attributes["value"]).value == 0):
                continue
            clone = ir.Module.parse(text)
            ops = clone.body.operations[i].regions[0].blocks[0].operations
            add = ops[j].operation
            add.results[0].replace_all_uses_with(add.operands[0])
            add.erase()
            yield "bypass +0", str(clone)


with ir.Context() as ctx:
    # This editor preserves the generic spelling. opt2 checks the real dialect.
    ctx.allow_unregistered_dialects = True
    text = Path("report.mlir").read_text()
    trial = Path("runs/trial.mlir")
    if not interesting("report.mlir"):
        raise SystemExit("cannot reproduce the original report")
    while True:
        for change, candidate in candidates(text):
            trial.write_text(candidate)
            accepted = interesting(trial)
            print(change, "accept" if accepted else "reject")
            if accepted:
                text = candidate
                break
        else:
            break
    Path("runs/small.mlir").write_text(text)
