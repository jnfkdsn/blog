"""Verified MT source -> exact placement -> CPU objects, PTX and a native launcher."""
import json
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from mtc import ROOT, compile_file
from .lower import emit
from .host import Bundle
from .partition import Unsupported, candidates, recognize


def save(file, obj):
    file.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def toolkit():
    if os.environ.get("MT_DISABLE_CUDA") == "1":
        return None
    cuda = Path(os.environ.get("CUDA", "/usr/local/cuda")).resolve()
    driver = next((p for p in [Path("/usr/lib/wsl/lib"), Path("/usr/lib/x86_64-linux-gnu"),
                                cuda/"lib64/stubs"] if (p/"libcuda.so").is_file()), None)
    if not driver or not (cuda/"include/cuda.h").is_file():
        return None
    flags = ["-DDEVICE", "-I"+str(cuda/"include"), "-L"+str(driver), "-lcuda"]
    if driver.name != "stubs":
        flags.append("-Wl,-rpath,"+str(driver))
    return flags


def generate(folder, graph, target):
    r = recognize(graph)
    ok, refused = candidates(r)
    opts = toolkit()
    if not opts:
        for plan in ok:
            if plan["route"] != "cpu":
                refused[plan["route"]] = "CUDA build disabled or toolkit incomplete"
        ok = [p for p in ok if p["route"] == "cpu"]
    if not ok or target in refused:
        raise Unsupported(refused[target if target != "auto" else "cpu"])
    routes = [p["route"] for p in ok]
    decision = dict(requested=target, selected=routes[0] if target=="auto" else target,
                    plans=ok, refused=refused, results=r.results)
    dot = emit(folder,r,"dot","cuda" in routes)
    post = emit(folder,r,"post","split" in routes)
    (folder/"plan.inc").write_text(f"""constexpr int M={r.m}, K={r.k}, N={r.n}, T={r.threads};
constexpr char order[] = "{''.join(r.results)}";
#ifdef DEVICE
constexpr bool return_c = {str('C' in r.results).lower()};
constexpr char dot_ptx[] = R"PTX({dot})PTX";
constexpr char post_ptx[] = R"PTX({post})PTX";
#endif
""")
    command = ["c++","-std=c++17","-O2","-I.",ROOT/"targets/runner.cpp","dot/cpu.o","post/cpu.o"]
    run([*command,"-o","host"],cwd=folder,check=True)
    if post:
        run([*command,*opts,"-o","device"],cwd=folder,check=True)
    return decision


def deploy(source, output, tool, target, opt):
    if target not in ("cuda","split","auto") or opt != "off":
        raise ValueError("use cpu with opt, or cuda/split/auto with opt='off'")
    dest = output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)/"bundle"
        folder.mkdir()
        path = folder/"source.mlir"
        path.write_text(source.program.mlir)
        save(folder/"call.json",source.program.schema)
        for action, file in (("verify","typed.mlir"),("graph","graph.json")):
            with (folder/file).open("w") as f:
                run([Path(tool).resolve(),action,path.name],cwd=folder,stdout=f,check=True)
        graph = json.loads((folder/"graph.json").read_text())
        if graph != source.program.graph:
            raise ValueError("front-end graph changed")
        try:
            decision = generate(folder,graph,target)
        except Unsupported as reason:
            if target != "auto":
                raise
            from mt import attach
            classic = Path(tmp)/"classic"
            compile_file(path,classic,tool,program=source.program)
            save(classic/"decision.json",dict(requested=target,selected="classic CPU",reason=str(reason)))
            classic.rename(dest)
            return attach(source,dest/"model.so")
        save(folder/"decision.json",decision)
        folder.rename(dest)
    return Bundle(source,dest)
