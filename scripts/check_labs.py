"""Test the downloaded labs in isolation after node scripts/publish-examples.mjs."""
import argparse
import json
import posixpath
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from package_labs import ENV, LABS, PAGES, PUBLIC, ROOT, lab_entries, published_files


def require(value, message):
    if not value:
        raise ValueError(message)


def run(folder, *cmd):
    if cmd[0] == "python3":
        cmd = (sys.executable, "-B", *cmd[1:])
    job = subprocess.run(cmd, cwd=folder, check=True, stdout=subprocess.PIPE,
                         encoding="utf-8", timeout=120)
    return job.stdout


def verify_archive(key, lab, tmp):
    with ZipFile(PUBLIC / "labs" / (key + ".zip")) as archive:
        names = [key + "/README.md"] + [key + "/examples/" + f for f in published_files(lab)]
        require(archive.namelist() == names, f"{key}: archive manifest differs")
        for filename in ("README.md", "RELEASES.md", "check.py", "releases.json", "tvm.txt"):
            require(f"{key}/examples/environments/{filename}" in names,
                    f"{key}: missing environment file {filename}")
        for name in names[1:]:
            relative = Path(name).relative_to(key)
            require(not set(relative.parts).intersection({"runs", "__pycache__", "node_modules"})
                    and not any(p.startswith(".") for p in relative.parts), name)
        if key in {"workloads", "language-models"}:
            require(f"{key}/examples/shared/models/mini_decoder.py" in names and
                    not any("/examples/triton/" in path for path in names), key)
        if key == "gemm":
            require(not any("/software_pipeline/" in path or "/register_pressure/" in path
                            for path in names), "GEMM imported a second experiment")
        for page in PAGES:
            if page.get("pack") == key:
                path = "examples/" + page["source"]
                require(key + "/" + path in names and path in archive.read(names[0]).decode(), path)
                guide = archive.read(key + "/" + path).decode()
                require("<!--@include:" not in guide and "<script setup>" not in guide, path)
                for href in re.findall(r"\]\((\.\.?/[^)#?\n]+)", guide):
                    dest = posixpath.normpath(posixpath.join(posixpath.dirname(path), href))
                    require(key + "/" + dest in names, f"{path}: missing {dest}")
        archive.extractall(tmp)
        intro = (Path(tmp) / names[0]).read_text(encoding="utf-8")
        first = ENV["labs"][key][0]
        require(ENV["profiles"][first]["label"] in intro and f"--lab {key}`" in intro, key)
        for entry in lab_entries(lab):
            folder = "examples/" + entry["folder"]
            require(f"]({folder}/README.md)" in intro and f"cd {folder}\n{entry['command']}\n" in intro,
                    f"{key}: missing manual link or command for {folder}")
        # Compare the actual files used by the commands. Decompress each only once.
        for name in names[1:]:
            source = ROOT / Path(name).relative_to(key)
            require((Path(tmp) / name).read_bytes() == source.read_bytes(), f"{name}: bytes differ")
    return Path(tmp) / key / "examples" / lab["include"][0]


def check_lab_index():
    profiles = ENV["profiles"]
    for key, ids in ENV["labs"].items():
        require(ids and set(ids) <= set(profiles), f"{key}: unknown or missing profile")
    for name in profiles:
        seen = set()
        while name:
            require(name in profiles and name not in seen, f"Bad profile inheritance: {name}")
            seen.add(name)
            name = profiles[name].get("extends")
    triton = json.loads((ROOT / "examples/triton/baseline.json").read_text())
    ref = profiles["triton"]
    require(ref["source"].endswith("/" + triton["source_commit"]) and
            ref["llvm"] == triton["llvm_dependency"] and
            ref["packages"]["triton"] == triton["version"], "Triton baseline differs")
    for name, version in {**ref["packages"], **profiles["torch-gpu"]["packages"]}.items():
        req = ROOT / "examples/pytorch-compiler/inductor/requirements.txt"
        require(f"{name}=={version}" in req.read_text().splitlines(), f"Inductor {name} differs")
    model = profiles["hf-qwen"]["model"].rsplit("/", 1)[-1]
    require(model in (ROOT / "examples/language-models/checkpoint/common.py").read_text(),
            "Qwen revision differs")
    # Check the linked working directory together with the command. The two
    # groups.py examples have different dependencies and teach different things.
    expected = {(entry["folder"], entry["command"]) for lab in LABS.values() for entry in lab_entries(lab)}
    expected.update({
        ("traditional/workshop", "python3 finish.py --case critical --trace"),
        ("traditional/workshop", "python3 bridge.py --case count --trace"),
        ("language-models/generation", "python3 copying.py"),
        ("language-models/checkpoint", "python3 groups.py"),
        ("mlir/bufferization", "mlir-opt storage.mlir --one-shot-bufferize=bufferize-function-boundaries"),
    })
    index = (ROOT / "examples/README.md").read_text(encoding="utf-8")
    rows = set()
    for line in index.splitlines():
        if not line.startswith("|"):
            continue
        cells = line.strip("|").split("|")
        cmd = re.search(r"`((?:python3|mlir-opt) [^`]+)`", cells[-1])
        if cmd:
            link = re.search(r"\]\(\./([^)]+)\)", cells[1])
            require(link and link[1].endswith("/"), f"Missing working directory: {line}")
            rows.add((link[1].rstrip("/"), cmd[1]))
    require(rows == expected,
            f"examples/README.md: missing {expected - rows}, unexpected {rows - expected}")


def check_optimization_table(folder):
    guide = (folder / "GUIDE.md").read_text(encoding="utf-8")
    commands = re.findall(r"^\|\s*`([^`]+)`\s*\|", guide, re.M)
    for name in ("propagation", "memory", "cost", "ordering", "faults", "groups"):
        entry = "groups" if name == "groups" else f"opt_demo {name}"
        cmd = f"python3 -m experiments.optimization.{entry}"
        require(cmd in commands, f"GUIDE.md: missing table command {cmd}")
        output = run(folder, *shlex.split(cmd))
        if name == "groups":
            require("('group', 0)" in output and "('replay', 0)" in output and "overflow" in output, cmd)
        else:
            require(output == (folder / f"results/opt-{name}.txt").read_text(encoding="utf-8"), cmd)


def traditional(folder, native):
    check_optimization_table(folder)
    for name in ("hand.s", "outside.s", "probe.s", "native_host.c", "runtime.c"):
        require((folder / "runtime" / name).is_file(), "Missing runtime input: " + name)
    # Two changes of binding and one change of aliasing.
    update = run(folder, "python3", "-m", "toycc", "programs/update.toy", "--run", "true", "10")
    require("result=7  calls=[7]" in update, update)
    for start, value, memory in [(1, 1, "[0, 1]"), (0, 0, "[1, 99]")]:
        out = run(folder, "python3", "-m", "toycc", "--emit", "ssa", "programs/mark.toy", "--opt", "--memory", "0,99",
                  "--run", "0:1", f"{start}:1", "1")
        require(out.count(f"{value} calls [1] memory {memory}") == 5, out)
    (folder / "runs").mkdir()
    for mode, regs, slots, moves in [("scan", 2, 3, 5), ("scan", 3, 1, 4), ("color", 3, 0, 3)]:
        tag = f"runs/{mode}{regs}"
        run(folder, "python3", "-m", "toycc", "--emit", "asm", "programs/backend.toy", "--alloc", mode, "--regs", str(regs),
            "--report", tag + ".txt", "-o", tag + ".s")
        table = (folder / (tag + ".txt")).read_text().split("swap params")[1]
        backedge = (folder / (tag + ".s")).read_text().split(".L.swap.B2:")[1].split("jmp .L.swap.B1")[0]
        require(int(re.search(r"save .*? slots (\d+)", table)[1]) == slots
                and backedge.count("movq ") - 1 == moves, tag)
    if native:
        run(folder, "python3", "-m", "experiments.backend.check_swap")


def workshop(folder, output):
    starter = {"starter/main.py", "fixtures/cases.py", "fixtures/__init__.py", "check.py", "README.md",
               "BRIDGE.md", "bridge.py", "checker/__init__.py", "checker/graph.py", "checker/verify.py"}
    starter.update({"labs/01-project.md", "labs/02-graph.md", "labs/03-delivery.md"})
    names = {"branch", "shadow", "count", "nested", "cascade", "self", "swap"}
    starter.update({"REWRITE.md", "MACHINE.md", "finish.py", "host/host.c", "host/caller.s"})
    starter.update(f"checker/{x}.py" for x in ("ir", "observe", "locations", "native"))
    cases = {"alias", "critical", "effects", "loop", "ordered", "prune", "swap", "update",
             "branch_only", "branch_shared"}
    machines = {"rotation", "holes", "pressure", "pressure_plain"}
    starter.update(f"units/{x}.json" for x in cases)
    starter.update(f"machines/{x}.json" for x in machines)
    starter.update(f"graphs/{name}.json" for name in names)
    require({f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file()} == starter,
            "unexpected file or missing fixture in starter")
    require(output.count('  {"stage":') == 18, "missing front-end case")
    for script in ("print('false')", "print('not JSON')"):
        proc = subprocess.run([sys.executable, "-B", "check.py", "--case", "line", "--",
                               sys.executable, "-c", script], cwd=folder, capture_output=True)
        require(proc.returncode == 1 and b"FAIL line" in proc.stderr, "checker accepted invalid data")
    report = run(folder, "python3", "bridge.py")
    require({line.split(":")[0] for line in report.splitlines()} == names, report)
    trace = run(folder, "python3", "bridge.py", "--case", "count", "--trace")
    require("body -> head -> body" in trace and "[3, 2, 1]" in trace, trace)

    later = run(folder, "python3", "finish.py")
    require({s.split(":")[0] for s in later.splitlines() if s and not s.startswith(" ")}
            == cases | machines, "missing later-stage inputs")
    require("across call: ['a', 'b']" in later, "missing call constraint")
    require("head -> head -> head -> exit" in run(folder, "python3", "finish.py",
            "--case", "critical", "--trace"), "critical backedge")
    # Execute the manual's two single-block replies. In particular, the SSA
    # operand is the incoming name x, not the type string i32 or the new value.
    manual = (folder / "BRIDGE.md").read_text(encoding="utf-8")
    replies = [json.loads(s) for s in re.findall(r"```json\n(.*?)\n```", manual, re.S)]
    require(len(replies) == 2, "keep the introductory flow and SSA examples executable")
    case = {"graph": {"entry": "in", "params": [["x", "i32"]],
                      "blocks": {"in": [["add", "x", "x", 1], ["ret", "x"]]}},
            "tests": [{"args": [2], "result": 3, "calls": []}]}
    (folder / "one.json").write_text(json.dumps(case), encoding="utf-8")
    for stage, reply in zip(("flow", "ssa"), replies):
        run(folder, "python3", "bridge.py", "--stage", stage, "--input", "one.json",
            "--", sys.executable, "-c", f"print({json.dumps(reply)!r})")
    replies[1]["blocks"]["in"][-1][1] = "x"
    proc = subprocess.run([sys.executable, "-B", "bridge.py", "--stage", "ssa", "--input",
                           "one.json", "--", sys.executable, "-c", f"print({json.dumps(replies[1])!r})"],
                          cwd=folder, capture_output=True, timeout=15)
    require(proc.returncode == 1 and b"in:2" in proc.stderr, "stale SSA operand slipped through")


def check_mlir_inputs(folder):
    # run.py changes its working directory to inputs/. Manual commands run at
    # the project root. Check their actual arguments even without LLVM in CI.
    manual = folder / "README.md"
    chapters = ROOT / "docs/book/courses/mlir/representation"
    command = re.compile(r"(?m)(?:^|`)(?:mlir-opt|runs/build/(?:inspect|model)) +([\w./-]+\.mlir)\b")
    for page in [manual, *chapters.glob("*.md")]:
        for path in command.findall(page.read_text(encoding="utf-8")):
            if path.startswith("runs/") or path == "collect.mlir":  # generated or reader-written
                continue
            require((folder / path).is_file(), f"{page.name}: missing MLIR input {path}")


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--lab", choices=sorted(LABS), action="append",
                         help="test only the named download (repeat to select several)")
    options.add_argument("--torch", action="store_true", help="include PyTorch CPU labs")
    options.add_argument("--mlir", action="store_true", help="include mlir-opt 20.1.8")
    options.add_argument("--tvm", action="store_true", help="include TVM 0.20.0 with LLVM")
    options.add_argument("--native", action="store_true", help="assemble and load trusted output on Linux x86-64")
    args = options.parse_args()
    check_lab_index()
    selected = set(args.lab or LABS)
    if args.torch and "language-models" in selected:
        # In a full checkout, putting examples/ on sys.path exposes the triton/
        # directory as a namespace package even in a CPU-only installation.
        full = ROOT / "examples" / "language-models/generation"
        require("step 20 NLL" in run(full, "python3", "copying.py"), "training in full tree")
    expected = {
        "processor": ["sign alone wrong 64 prefix checks 2048", "recorded trace: completed / cancelled (2, 0)"],
        "architecture": ["rounded product 00000000 single rounding 32800000", "independent 5.0 shared -91.0"],
        "minitensor": ["pair returns [3, 5]", "fork returns [8, 10]"],
        "traditional": ["result=10  calls=[7]"],
        "workshop": [f'"stage": "{name}"' for name in ("scan", "parse", "bind", "run")],
        "mlir-workshop": ["shadow(true, 10) -> 10  calls=[7]", "update(true, 10) -> 7  calls=[7]"],
        "semantics": ["dynamic shadow: 11", "big: value 3"],
        "program-analysis": ["H.0 n, writes: {0, 1, 2}", "audit: H", "MOP 3 MFP ?", "MOP ? MFP ?"],
        "tensor-algebra": ["Z[2,1] <- Y[2,3] <- X[3,2]", "wrong slice matches source False"],
        "principles": ["same program, calls 2", "B [[0.5, 7.5], [3.5, 0.5]]"],
        "language-models": ["prefix / finished 1/2 1/8"],
        "inference": ["已知 8 KV 7", "选出 13"],
        "inference-optimization": ["第 1 轮 AB", "64 对", "第 2 轮 CA", "A[16]", "23 对"],
        "vllm": ["核心新增 [6602]", "前端累计 [6602, 11]"],
        "distributed-inference": ["Qwen3-0.6B normal prompt 27", "n 28 choice/ref 3538 3538", "n 30 choice/ref 264 264"],
        "inference-kernels": ["flash_fwd_splitkv_combine_kernel", "changed 686 of 7680"],
        "inference-rows": ["three ", "cache ", "boundary ", "no-start "],
        "hardware": ["y[3] before / after early overwrite = 16 24"],
        "gemm": ["TTGIR copies=0 ", "TTGIR copies=6 ", "PTX=9", "TTIR identical"],
        "inductor": ["before/output_code.py:57", "after/output_code.py:194"],
    }
    if args.torch:
        expected["workloads"] = ['"kv_bytes": 1536']
    if args.tvm:
        expected["tvm"] = ["bias [0.5, -0.5]", "bias [0.5, 4.0]"]
    if args.mlir:
        expected["mlir"] = ["@choose_scf", "cf.cond_br"]
    for key, lab in LABS.items():
        if key not in selected:
            continue
        with TemporaryDirectory() as tmp:
            folder = verify_archive(key, lab, tmp)
            root = Path(tmp) / key
            require(key + " · " + ENV["labs"][key][0] + " " in
                    run(root, "python3", "examples/environments/check.py", "--list"), key)
            if key in expected and ENV["labs"][key][0] == "py39":
                run(root, "python3", "examples/environments/check.py", "--lab", key)
            if key == "mlir":
                check_mlir_inputs(folder)
                run(folder, "python3", "-c", "import unit, check_mlir")
                for name, result in (("shadow", 10), ("update", 11)):
                    call = run(folder, "python3", "read_source.py", name, "run")
                    require(f"result={result}  calls=[11]" in call, call)
                toy = folder.parents[1] / "traditional/toycc"
                require((toy / "frontend/tree.py").is_file() and not (toy / "backend").exists(),
                        "MLIR needs only the teaching front end, fixtures and CFG")
            if key not in expected:
                print(key, "archive only")
                continue
            output = run(folder, *shlex.split(lab["command"]))
            require(all(s in output for s in expected[key]), key + ": " + output[:300])
            if key == "processor":
                run(folder, "python3", "check_machine.py")
                run(folder, "python3", "check_pipeline.py")
                run(folder, "python3", "check_storage.py")
            if key == "architecture":
                require("same result 44 of 256" in run(folder.parent / "representations", "python3", "axes.py"),
                        "broadcast axis counterexample")
                run(folder.parent / "planning", "python3", "choices.py")
                run(folder.parent / "planning", "python3", "graph.py")
                run(folder.parent / "versions", "python3", "test_versions.py")
                run(folder.parent / "targets", "python3", "placement.py")
                run(folder.parent / "targets", "python3", "events.py")
                run(folder.parent / "feedback", "python3", "test_vm.py")
                run(folder.parent / "evolution", "python3", "rows.py")
                run(folder.parent / "evolution", "python3", "study.py")
                execution = folder.parent / "execution"
                run(execution, "python3", "test_plan.py")
                if args.native:
                    run(execution, "python3", "native.py")
            elif key == "minitensor":
                run(folder, "python3", "test_frontends.py")
                run(folder, "python3", "test_tensors.py")
                run(folder, "python3", "schedules.py")
                run(folder, "python3", "test_targets.py")
                run(folder, "python3", "evolution.py")
                run(folder, "python3", "residency.py")
            elif key == "traditional":
                traditional(folder, args.native)
                require(not (folder / "workshop").exists() and not (folder.parent / "mlir").exists(),
                        "reference package includes unrelated projects")
                run(folder, "python3", "-m", "unittest", "tests.test_driver")
            elif key == "semantics":
                run(folder, "python3", "effects.py", "--check")
                run(folder, "python3", "-m", "unittest", "discover")
            elif key == "program-analysis":
                run(folder, "python3", "-m", "unittest", "test_dataflow")
                run(folder.parent / "abstract", "python3", "-m", "unittest", "test_abstract")
                run(folder.parent / "sparse", "python3", "-m", "unittest", "test_sparse")
                run(folder.parent / "placement", "python3", "-m", "unittest", "test_placement")
                run(folder.parent / "memory", "python3", "-m", "unittest", "test_memory")
                run(folder.parent / "calls", "python3", "-m", "unittest", "test_calls")
                run(folder.parent / "precision", "python3", "-m", "unittest", "test_precision")
                run(folder.parent / "project", "python3", "-m", "unittest", "test_project")
            elif key == "tensor-algebra":
                run(folder, "python3", "-m", "unittest", "test_coordinates")
                reconstruction = folder.parent / "reconstruction"
                run(reconstruction, "python3", "-m", "unittest", "test_reconstruction")
                run(folder.parent / "products", "python3", "-m", "unittest", "test_products")
                run(folder.parent / "contractions", "python3", "-m", "unittest", "test_contractions")
                run(folder.parent / "algebras", "python3", "-m", "unittest", "test_algebras")
                if args.torch:
                    run(folder.parent / "algebras", "python3", "-m", "unittest", "test_driver")
                    require("fixed pairings OK" in run(folder.parent / "algebras", "python3", "check_project.py", "--audit"), key)
                    require("linear -7.0 full 13.0" in run(folder.parent / "contractions", "python3", "library.py"), key)
                    require("score 697.0" in run(reconstruction, "python3", "library.py"), key)
                    require("scatter_add [15, 20, 40]" in run(folder, "python3", "library.py"), key)
            elif key == "principles":
                run(folder, "python3", "-m", "unittest", "test_unit")
                tensors = folder.parent / "tensors"
                run(tensors, "python3", "-m", "unittest", "test_semantics")
                transform = folder.parent / "transform"
                run(transform, "python3", "-m", "unittest", "test_transform")
                require("reuse [99, 3] [99, 3] after" in run(transform, "python3", "orders.py"), key)
                schedules = folder.parent / "schedules"
                run(schedules, "python3", "-m", "unittest", "test_schedules")
                require("t[0,16] 0 max 47 y[0,16] -47" in run(schedules, "python3", "matrix.py"), key)
                storage = folder.parent / "storage"
                run(storage, "python3", "-m", "unittest", "test_storage")
                require("A[3,1] 99 copy[3,1] 21" in run(storage, "python3", "views.py"), key)
                versions = folder.parent / "versions"
                run(versions, "python3", "-m", "unittest", "test_versions")
                require("at (1,2) 19 x 4 y -2" in run(versions, "python3", "dispatch.py"), key)
                run(versions, "python3", "read_samples.py")
                state = folder.parent / "state"
                selection = folder.parent / "selection"
                run(state, "python3", "-m", "unittest", "test_state")
                run(selection, "python3", "-m", "unittest", "test_selection")
                require("first result still held" in run(state, "python3", "weights.py"), key)
                require("expired view" in run(selection, "python3", "compact.py"), key)
                run(selection, "python3", "caller.py", "--preview")
                if args.native:
                    run(versions, "python3", "check_native.py")
                    if args.torch:
                        run(versions, "python3", "compile_fx.py")
                        run(versions, "python3", "run_choice.py")
                    run(schedules, "python3", "native.py")
                    run(storage, "python3", "host.py")
                if args.tvm:
                    run(schedules, "python3", "blocks.py")
                if args.torch:
                    run(state, "python3", "buffer.py")
                    run(state, "python3", "old_weight.py")
                    run(state, "python3", "unused_gradient.py")
                    run(state, "python3", "replay.py")
                    run(selection, "python3", "sum_graph.py")
                    run(schedules, "python3", "addmm.py")
                    run(storage, "python3", "torch_views.py")
                    uses = run(folder, "python3", "uses.py")
                    require("['add', 'output']" in uses and "['add[0]', 'add[1]', 'return[1]']" in uses, key)
                    run(folder, "python3", "capture.py")
                    run(tensors, "python3", "export_shapes.py")
                    run(tensors, "python3", "tensor_shift.py")
                    run(transform, "python3", "check_fx.py")
            elif key == "mlir-workshop":
                examples = root / "examples"
                require((folder.parent / "ir-construction/src/runtime.c").is_file() and
                        not (folder.parent / "scalar-compiler").exists() and
                        not (folder.parent / "tensor-compiler").exists() and
                        not (folder.parent / "ir-construction/src/from_tree.cpp").exists() and
                        not (examples / "traditional/toycc/ir").exists(),
                        "MLIR workshop needs the front end and runtime only")
                run(folder, "python3", "-m", "unittest", "test_workshop", "test_checked", "test_views", "test_delivery")
            elif key == "workshop":
                workshop(folder, output)
            elif key == "mlir":
                require(output.strip() == (folder / "results/choose-cf.mlir").read_text().strip(), key)
                bad = subprocess.run(["mlir-opt", "inputs/bad.mlir"], cwd=folder,
                                     capture_output=True, text=True, timeout=15)
                require(bad.returncode == 1 and "does not dominate this use" in bad.stderr, bad.stderr)
                b = folder.parent / "bufferization"
                result = run(b, "mlir-opt", "storage.mlir", "--one-shot-bufferize=bufferize-function-boundaries")
                require(result.strip() == (b / "results/storage.mlir").read_text().strip(), "bufferization")
            elif key == "language-models" and args.torch:
                gqa = run(folder.parent / "checkpoint", "python3", "groups.py")
                require("H,G 4 2 index [0, 0, 1, 1]" in gqa and "K per query" in gqa
                        and "V per query" in gqa and "K storage bytes" in gqa, "GQA output differs")
                for name in ("generation/copying.py", "generation/rotary.py", "checkpoint/merge.py"):
                    path = folder.parent / name
                    run(path.parent, "python3", path.name)
            elif key == "workloads":
                require([row["kv_bytes"] for row in json.loads(output)["trace"]]
                        == [1536, 2048, 2560, 3072], "wrong KV sizes")
            elif key == "inference":
                require(not (folder / "workshop").exists() and not (folder.parent / "triton").exists(), key)
                require("已知 6 KV 5" in run(folder, "python3", "run.py", "request", "--stop", "198"), key)
                require("cancel" in run(folder, "python3", "run.py", "check"), key)
                require("heads [1, 3]" in run(folder, "python3", "comparisons/read.py"), key)
                require("total 4840177664" in run(folder, "python3", "costs.py"), key)
                require("d4x4096" in run(folder, "python3", "timings.py"), key)
                require("moved 0 to 4" in run(folder, "python3", "pages.py"), key)
                require("vs one block" in run(folder, "python3", "page_query.py"), key)
                require("serial_checked" in run(folder, "python3", "run.py", "schedule"), key)
                require("evictions" in run(folder, "python3", "observe.py", "results/rebuild.json"), key)
                if args.torch:
                    run(folder, "python3", "-m", "unittest", "discover", "-s", "checks")
                else:
                    run(folder, "python3", "-m", "unittest", "checks.test_costs", "checks.test_pages", "checks.test_schedule")
            elif key == "inference-rows":
                root = folder.parent
                require({x.relative_to(root).as_posix() for x in root.rglob("*") if x.is_file()}
                        == {"workshop/"+f for f in ("README.md","starter.py","check.py","cases.json")},
                        "planner reference leaked into starter")
                require(not (root.parent / "shared").exists() and len(output.splitlines()) == 8, key)
                bad = subprocess.run([sys.executable, "-B", "check.py", "--", sys.executable,
                                      "-c", "print('{}')"], cwd=folder, capture_output=True)
                require(bad.returncode == 1 and b"FAIL three" in bad.stderr, key)
            elif key == "inductor":
                require(output.count("extern_kernels.mm") == 3 and output.count("extern_kernels.bmm") == 1, key)
            elif key == "hardware":
                require("2 True 21 0" in run(folder, "python3", "npu/event_order.py"), key)
                run(folder, "python3", "gpu/tensor_core/mma_tile.py")
            print(key, "archive + replay OK")


if __name__ == "__main__":
    main()
