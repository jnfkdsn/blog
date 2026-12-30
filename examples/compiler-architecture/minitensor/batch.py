"""Compile two row programs. Their batch loop belongs to the host, not mt-opt."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

import mt
from mtc import ROOT
from reference.scalar import compare
from tensors import center


@mt.function
def plain(x, w):
    return x @ w


@mt.function
def packed(x, p):
    return x @ mt.transpose(p)


@mt.function
def post(c, b):
    return mt.relu(mt.bias_add(c, b))


# Slot names are part of the instruction type. No indirect addressing.
OPS = {
    "linear": [("alloc C", "allocate"), ("call dot X W C", "dot"),
               ("call post C b Y", "post"), ("free C", "release"), ("return Y", "finishY")],
    "center": [("call center X Z mu", "center"), ("return Z mu", "finishPair")],
}


def interface(rows):
    return dict(dot=(packed if rows == 4 else plain,
                     [(rows, 3), (2, 3) if rows == 4 else (3, 2)]),
                post=(post, [(rows, 2), (2,)]),
                center=(center, [(rows, 3)]))


def probe(fn, op, rows):
    x = [[float(i+1), .5, -1.] for i in range(rows)]
    w = [[1., 2.], [3., -1.], [4., 0.]]
    args = dict(dot=[x, list(map(list, zip(*w))) if rows == 4 else w],
                post=[[[float(i), -1.] for i in range(rows)], [-1., 2.]],
                center=[x])[op]
    actual, want = fn(*args), fn.source.reference(*args)
    if op != "center":
        actual, want = [actual], [want]
    compare(fn.source.program.graph, actual, want)


def kernel(dest, tool, rows, name, mode="auto"):
    body, shapes = interface(rows)[name]
    fn = mt.compile(body, inputs=[mt.TensorSpec(s) for s in shapes],
                    output=dest, tool=tool, opt=mode)
    probe(fn, name, rows)
    if name == "dot" and rows == 4:
        region, = json.loads((dest / "schedule.json").read_text())["regions"]
        assert region["schedule"] == "prepacked" and region["rhs"] == 1
    return fn.source.program.graph


def cpp(obj):
    return json.dumps(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def build(root, tool):
    package = root / "service"
    package.mkdir(parents=True, exist_ok=False)
    manifest = dict(format="mt.rows.1", language="mt.static.3", abi="mt_run_v1",
                    mode="ordered_f32", target="x86_64-linux", order="dense CPU f32",
                    dependencies=["glibc", "libm", "libstdc++", "libgcc_s"],
                    parameters="mutable by whole snapshot, W[3,2] b[2], none frozen",
                    bind={"M": "X.size[0]", "range": [2, 8], "X": ["M", 3]},
                    outputs={"linear": [["M", 2]], "center": [["M", 3], ["M", 1]]},
                    priority=["four", "one"],
                    variants={"four": {"rows": 4, "X_alignment": 16, "required": False},
                              "one": {"rows": 1, "X_alignment": 4, "required": True}})
    # The direct host and the checked instruction stream have one source.
    text = []
    instructions = []
    for entry, ops in OPS.items():
        stmt = "".join("f." + method + "(); " for _, method in ops)
        text.append("static void direct_" + entry + "(Frame &f) { " + stmt + "}")
        text.append(f"static constexpr size_t {entry}_first={len(instructions)}, "
                    f"{entry}_end={len(instructions)+len(ops)};")
        instructions.extend(ops)
        (package / (entry + ".plan")).write_text("".join(op + "\n" for op, _ in ops))
    text.append("static const Step table[] = {")
    for op, method in instructions:
        text.append('  {"' + op + '", &Frame::' + method + '},')
    text.append("};")
    for tag in manifest["priority"]:
        v = manifest["variants"][tag]
        folder = package / tag
        folder.mkdir()
        graphs = {}
        for name in interface(v["rows"]):
            dest = root / "ir" / tag / name
            graphs[name] = kernel(dest, tool, v["rows"], name)
            copyfile(dest / "model.so", folder / (name + ".so"))
        v["graphs"] = graphs
        literals = ", ".join(map(cpp, graphs.values()))
        text.append("static const Variant " + tag + " = {" + json.dumps(tag) +
                    ", %d, %d, {%s}};" % (v["rows"], v["X_alignment"], literals))
    lo, hi = manifest["bind"]["range"]
    text.append(f"static constexpr int low={lo}, high={hi};")
    metadata = json.dumps(manifest, indent=2) + "\n"
    (package / "manifest.json").write_text(metadata)
    text.append("static const char *manifest = " + json.dumps(metadata) + ";")
    (root / "host.inc").write_text("\n".join(text) + "\n")
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-pthread",
                    "-I", root, ROOT/"runtime/service.cpp", "-ldl", "-o", package/"serve"],
                   check=True)
    # Same graph and ABI, different loop/scratch implementation for a rebind.
    replacement = root / "alternative"
    graph = kernel(replacement, tool, 1, "post", "off")
    assert graph == manifest["variants"]["one"]["graphs"]["post"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, default=ROOT/"runs/build/mt-opt")
    cli.add_argument("-o", "--output", type=Path, required=True)
    args = cli.parse_args()
    path = args.output.resolve()
    if path.exists():
        cli.error("choose a fresh directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp)/"candidate"
        build(root, args.tool)
        subprocess.run(["./serve", "check"], cwd=root/"service", check=True)
        root.rename(path)


if __name__ == "__main__":
    main()
