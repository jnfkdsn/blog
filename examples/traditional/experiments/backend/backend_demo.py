"""Regenerate linked code, evidence and one contained wrong-code experiment."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import subprocess

from toycc import native
from toycc.backend.x86.allocate import allocate
from toycc.backend.x86.machine import select
from experiments.optimization.opt_demo import build
from toycc.driver import read_module
from toycc.transforms.optimizer import optimize
from toycc.driver import compile_asm
from toycc.backend.x86.x86 import emit, frame_for, listing

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / "programs" / "backend.toy").read_text()


def observations():
    out = {}
    for mode in ("stack", "scan", "color"):
        report = []
        asm = compile_asm(TEXT, mode=mode, report=report)
        out[mode] = "".join(report)
        out[mode + "-asm"] = asm
    for file in ("scalar", "failures", "mark"):
        report = []
        compile_asm((ROOT / "programs" / (file+".toy")).read_text(), report=report)
        out[file] = "".join(report)
    fn, ir = build("backend")
    rows = []
    for name in ("bridge", "swap", "pressure"):
        facts, _ = allocate(select(fn[name], ir[name]))
        rows.append(name)
        for i, (point, values) in enumerate(facts.points):
            rows.append(f"{i:2} {point:10} " + " ".join(sorted(values)))
        for v, neighbors in facts.conflicts.items():
            rows.append(v + " : " + " ".join(sorted(neighbors)))
    out["points"] = "\n".join(rows) + "\n"
    out["choices"] = choices()
    return out


def choices():
    """Print the same intermediate and physical decisions that the emitter consumes."""
    rows = []
    for source, name in [("backend", "plan"), ("scalar", "unused"),
                         ("backend", "edge"), ("mark", "mark")]:
        fn, raw = build(source)
        optimized, _ = optimize(fn, raw)
        for opt, reorder in [(False, False), (False, True), (True, True)]:
            if (not reorder and name in ("edge", "mark")) or (opt and name == "plan"):
                continue
            ir = optimized if opt else raw
            m = select(fn[name], ir[name], reorder=reorder)
            facts, home = allocate(m, mode="scan", registers=2)
            frame = frame_for(home)
            peak = max(len(group) for _, group in facts.points)
            rows.extend([f"{name} opt={opt} schedule={reorder}",
                         f"peak={peak} across={len(facts.across)} slots={frame.slots} "
                         f"pad={frame.pad} sub={frame.space}",
                         listing(name, m, facts, home), emit(name, m, home), ""])
    return "\n".join(rows).rstrip() + "\n"


def link(directory, asm):
    def run(*args):
        return subprocess.check_output(args, cwd=directory, text=True)

    (directory/"module.s").write_text(asm)
    run("gcc", "-c", "module.s", "-o", "module.o")
    run("gcc", "-c", ROOT / "runtime/native_host.c", "-o", "host.o")
    run("gcc", "-c", ROOT / "runtime/runtime.c", "-o", "runtime.o")
    common = ["gcc", "-no-pie", "host.o", "module.o", "runtime.o", ROOT / "runtime/hand.s", ROOT / "runtime/probe.s"]
    missing = subprocess.run(common + ["-o", "incomplete"], cwd=directory, text=True,
                             capture_output=True)
    if not missing.returncode or "outside" not in missing.stderr:
        raise AssertionError("missing outside should fail to link")
    run(*common, ROOT / "runtime/outside.s", "-o", "demo")
    host = run("./demo")
    if not host.startswith("hand result=13 calls 7\nbridge result=13 calls 7\nswap result=-19 calls\n"):
        raise AssertionError(host)
    obj = run("objdump", "-dr", "module.o")
    exe = run("objdump", "-d", "demo")
    out = ["Missing outside: link failed as expected", host, "Symbols in module.o"]
    out.extend(x for x in run("readelf", "-Ws", "module.o").splitlines()
               if x.endswith((" toy_fn_bridge", " outside", " toy_error")))
    out.append("Relocations in module.o")
    out.extend(run("readelf", "-Wr", "module.o").splitlines()[2:6])
    for label, dis in (("Object", obj), ("Executable", exe)):
        out.extend([label, re.search(r"(?ms)^[0-9a-f]+ <toy_fn_bridge>:.+?^$", dis)[0]])
    out.append("Loadable segments")
    out.extend(x for x in run("readelf", "-Wl", "demo").splitlines() if x.strip().startswith("LOAD"))
    return "\n".join(out) + "\n"


def fault(asm):
    # This one-off mutation is specific to bridge's stack layout. It never changes
    # the allocator. Use the same host for both copies.
    prefix, tail = asm.split("toy_fn_bridge:\n")
    body, suffix = tail.split(".size toy_fn_bridge,")
    bad = body.replace("movq %rax, -8(%rbp)", "movq %rax, %r10").replace(
        "movl -8(%rbp), %eax", "movl %r10d, %eax")
    fn = read_module(TEXT)[1]["bridge"]
    changed = prefix + "toy_fn_bridge:\n" + bad + ".size toy_fn_bridge," + suffix
    lines = []
    for label, version, expected in (("stack", asm, 13), ("fault", changed, 97)):
        answer = native.invoke(native.load(version), fn, "bridge", (5,), None)
        if answer != (expected, [7], None):
            raise AssertionError(answer)
        lines.append(f"{label} {answer}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace the selected reference outputs")
    args = parser.parse_args()
    out = observations()
    with TemporaryDirectory() as temp:
        out["elf"] = link(Path(temp), out["scan-asm"])
    out["fault"] = fault(out["stack-asm"])
    for name, text in out.items():
        text = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
        path = ROOT/"results"/("backend-" + name + ".txt")
        if args.write:
            path.write_text(text)
        elif name == "elf":
            print(text)  # Addresses and encodings depend on the local toolchain.
        elif path.read_text() != text:
            raise AssertionError(path.name)
        else:
            print("OK", path.name)
