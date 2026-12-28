"""Rebuild with LLVM/MLIR 20.1.8. Reading the archive never runs a GPU."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

import models

HERE = Path(__file__).resolve().parent
RUN, RECORDS = HERE / "runs", HERE / "results"
NVPTX = "--gpu-lower-to-nvvm-pipeline=cubin-chip=sm_80 cubin-features=+ptx70 cubin-format=isa opt-level=2"
OUTLINE = "--gpu-kernel-outlining"
SINK = "--gpu-launch-sink-index-computations"


def run(*args, src=None):
    return subprocess.run(args, cwd=RUN, input=src, check=True, text=True, stdout=subprocess.PIPE).stdout


def opt(src, *flags):
    return run("mlir-opt", "--verify-each", *flags, src=src)


def assembly(binary):
    # This pipeline emits a single object containing ASCII assembly and a final NUL.
    text = re.search(r'assembly = "((?:[^"\\]|\\.)*)"', binary).group(1)
    text = re.sub(r'\\([0-9a-fA-F]{2}|.)',
                  lambda m: chr(int(m[1],16)) if len(m[1]) == 2 else m[1], text)
    return text.removesuffix("\0")


def build():
    RUN.mkdir(exist_ok=True)
    for tool in ("mlir-opt","mlir-translate","llc"):
        assert "20.1.8" in run(tool,"--version"), tool
    files = {}
    def keep(name, text):
        if name.endswith(".mlir"):
            text = "\n".join(line.rstrip() for line in text.splitlines()).rstrip()+"\n"
        files[name] = text
        (RUN/name).write_text(text)
        return text
    keep("models.txt", models.report())
    par = (HERE/"parallel.mlir").read_text()
    mapping = keep("mapped.mlir", opt(par,"--gpu-map-parallel-loops"))
    keep("parallel-launch.mlir",opt(mapping,"--convert-parallel-loops-to-gpu"))
    for width in (4,6,2):
        schedule = (HERE/"map-forall.mlir").read_text().replace("[4, 1, 1]",f"[{width}, 1, 1]")
        (RUN/"map.mlir").write_text(schedule)
        p = subprocess.run(["mlir-opt","--transform-preload-library=transform-library-paths=map.mlir",
                            "--transform-interpreter","--verify-each"],cwd=RUN,
                           input=(HERE/"forall.mlir").read_text(),capture_output=True,text=True)
        if width == 2:
            assert p.returncode and "overflows the number" in p.stderr, p.stderr
            keep("too-few.txt",next(line.split("error: ",1)[1] for line in p.stderr.splitlines()
                                     if "error: " in line and "overflows" in line)+"\n")
        else:
            assert p.returncode == 0, p.stderr
            keep(f"threads-{width}.mlir", p.stdout)
    src = (HERE/"exchange.mlir").read_text()
    barrier = []
    for label, variant in (("exchange",src), ("self",src.replace("%tile[%j]", "%tile[%tx]")),
                           ("duplicate",src.replace("gpu.barrier","gpu.barrier\n        gpu.barrier"))):
        result = opt(variant,"--gpu-eliminate-barriers")
        barrier.append(f"{label}: {variant.count('gpu.barrier')} -> {result.count('gpu.barrier')}")
        (RUN/f"{label}-after.mlir").write_text(result)
    keep("barriers.txt","\n".join(barrier)+"\n")
    for name, flags in (("exchange",[]),("sink",[SINK])):
        out = keep(name+"-outlined.mlir",opt(src,*flags,OUTLINE))
        if name == "exchange":
            keep("nvvm.mlir",opt(out,"--pass-pipeline=builtin.module(convert-scf-to-cf,"
                 "gpu.module(convert-gpu-to-nvvm,reconcile-unrealized-casts))"))
            keep("target.mlir",opt(out,"--nvvm-attach-target=chip=sm_80 features=+ptx70"))
        binary = keep(name+"-binary.mlir",opt(out,NVPTX))
        keep(name+".ptx",assembly(binary))
        host = keep(name+".ll",run("mlir-translate","--mlir-to-llvmir",src=binary))
        run("llc","-mtriple=x86_64-pc-linux-gnu","-relocation-model=pic",
            "-filetype=obj","-o",name+".o",src=host)
        names = sorted(line.split()[-1] for line in run("nm","-u",name+".o").splitlines())
        keep(name+"-imports.txt","\n".join(names)+"\n")
    stage = (HERE/"stages.mlir").read_text()
    def to_nvvm(text):
        return opt(text,"--pass-pipeline=builtin.module(gpu.module("
                   "convert-nvgpu-to-nvvm,convert-gpu-to-nvvm,reconcile-unrealized-casts))")
    nv = to_nvvm(stage)
    keep("stages-nvvm.mlir",nv)
    code = keep("stages.ptx",assembly(opt(stage,NVPTX)))
    # Static controls only. No host for these kernels. Number groups by
    # submission order in this straight-line input; no general IR parsing.
    lines = []
    for label, text in (("original",stage),
                        ("first-token",stage.replace("wait %g0","wait %g1",1)),
                        ("last-count",stage.replace("numGroups = 0","numGroups = 1",1))):
        groups, triples = [], []
        for line in text.splitlines():
            if " = nvgpu.device_async_create_group" in line:
                groups.append(line.split()[0])
            match = re.search(r"device_async_wait (%\w+) \{numGroups = (\d+)",line)
            if match:
                triples.append((len(groups),int(match[2]),groups.index(match[1])))
        assert len(triples) == 3
        fail = [g for J,p,g in triples if g >= J-p]
        if label == "original":
            assert [g for J,p,g in triples] == [0,1,2] and not fail
        obj = assembly(opt(text,NVPTX))
        same = to_nvvm(text) == nv, obj == code
        lines.append(f"{label} (J,p,g)={triples} unproved={fail} same NVVM,PTX={same}")
        if label != "original":
            (RUN/(label+".ptx")).write_text(obj)
    keep("waits.txt","\n".join(lines)+"\n")
    return files


def check(f):
    assert f["models.txt"] == models.report()
    assert all("processor = "+d in f["mapped.mlir"] for d in ("block_x","thread_x"))
    assert "gpu.launch " in f["parallel-launch.mlir"]
    for width, guards in ((4,1),(6,2)):
        code = f[f"threads-{width}.mlir"]
        assert "gpu.launch " in code and code.count("scf.if ") == guards
    assert "resources 2" in f["too-few.txt"]
    assert f["barriers.txt"].splitlines() == ["exchange: 1 -> 1","self: 1 -> 1","duplicate: 2 -> 1"]
    for name, count in (("exchange",14),("sink",11)):
        out = f[name+"-outlined.mlir"]
        assert "gpu.launch_func async" in out and "@exchange_kernel::@exchange_kernel" in out
        assert "workgroup(" in out and "#gpu.address_space<workgroup>" in out
        ptx = f[name+".ptx"]
        assert ptx == assembly(f[name+"-binary.mlir"])
        assert ".target sm_80" in ptx and ".entry exchange_kernel(" in ptx
        assert len(re.findall(r"^\s*\.param ",ptx,re.M)) == count
        assert ptx.index("st.shared") < ptx.index("bar.sync") < ptx.index("ld.shared")
        code = f[name+".ll"]
        assert "define void @_mlir_ciface_exchange(" in code
        assert re.search(r"call void @mgpuLaunchKernel\([^\n]*i64 "+str(count)+r"\)",code)
        calls = re.findall(r"call (?:ptr|void) @(mgpu\w+)\(",code)
        relevant = ["mgpuMemcpy","mgpuModuleLoadJIT","mgpuModuleGetFunction","mgpuLaunchKernel",
                    "mgpuModuleUnload","mgpuMemcpy","mgpuStreamSynchronize"]
        assert [c for c in calls if c in relevant] == relevant
        assert set(calls) <= set(f[name+"-imports.txt"].split())
    assert "#nvvm.target" in f["target.mlir"]
    assert "nvvm.barrier0" in f["nvvm.mlir"]
    assert "nvvm.cp.async.wait.group 0" in f["stages-nvvm.mlir"]
    waits = f["waits.txt"].splitlines()
    assert len(waits) == 3
    for row, suffix in zip(waits,("[] same NVVM,PTX=(True, True)",
                                  "[1] same NVVM,PTX=(True, True)",
                                  "[2] same NVVM,PTX=(False, False)")):
        assert row.endswith("unproved="+suffix)
    trace = re.findall(r"cp\.async\.wait_group \d|cp\.async\.commit_group|bar\.sync|ld\.shared",f["stages.ptx"])
    assert [t.split(".")[-1] for t in trace] == [
        "commit_group","commit_group","wait_group 1","sync","shared","sync",
        "commit_group","wait_group 1","sync","shared","wait_group 0","sync","shared"]


def link():
    mlir = Path(os.environ["MLIR_SRC"]).resolve()
    cuda = Path(os.environ.get("CUDA_HOME","/usr/local/cuda")).resolve()
    driver = Path(os.environ.get("CUDA_DRIVER_DIR",cuda/"lib64")).resolve()
    for name in ("exchange","sink","stages","first-token","last-count"):
        run(cuda/"bin/ptxas","-arch=sm_80",name+".ptx","-o",name+".cubin")
    run("g++","-O2","-std=c++17","-I"+str(cuda/"include"),"-I"+str(mlir/"include"),
        "-c",mlir/"lib/ExecutionEngine/CudaRuntimeWrappers.cpp","-o","runtime.o")
    for name in ("exchange","sink"):
        wrappers = ["ModuleLoadJIT","ModuleGetFunction","Memcpy","LaunchKernel","StreamSynchronize"]
        run("g++","-O2","-std=c++17","-I"+str(cuda/"include"),HERE/"host.cpp",name+".o","runtime.o",
            "-L"+str(driver),"-lcuda",*["-Wl,--wrap=mgpu"+x for x in wrappers],"-o","call-"+name)
    print("Assembled five offline objects. Linked two hosts with embedded PTX. No launch yet.")


def device():
    logs = []
    for name, mode in (("exchange","base"),("sink","sink"),("exchange","tag")):
        p = subprocess.run(["./call-"+name,name+".ptx",mode],cwd=RUN,text=True,capture_output=True)
        # The upstream wrappers may report a failed driver call only on stderr.
        if p.returncode or p.stderr:
            sys.exit(f"{mode}: exit={p.returncode}\n{p.stdout}\n{p.stderr}")
        logs.append(p.stdout)
    log = "".join(logs)
    (RUN/"device.txt").write_text(log)
    print(log,end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("build","compare","link","device"):
        parser.add_argument("--"+name,action="store_true")
    a = parser.parse_args()
    if not __debug__:
        parser.error("use Python without -O")
    if (a.compare or a.link or a.device) and not a.build:
        parser.error("use --build with --compare, --link or --device")
    def archive():
        return {p.name:p.read_text() for p in RECORDS.iterdir() if p.is_file()}
    f = build() if a.build else archive()
    check(f)
    print("rebuilt" if a.build else "read archive",len(f),"records; model and IR checks passed")
    if a.compare:
        ref = archive()
        assert f.keys() == ref.keys(),f.keys() ^ ref.keys()
        for key,text in f.items():
            assert ref[key] == text,key
        print("matches all archived texts")
    if a.link or a.device:
        link()
    if a.device:
        device()


if __name__ == "__main__":
    main()
