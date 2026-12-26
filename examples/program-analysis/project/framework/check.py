"""MLIR and Triton are independent observations. Never overwrite tracked records."""
import argparse
from pathlib import Path
import re
from subprocess import run

HERE = Path(__file__).resolve().parent


def execute(*cmd, text=None):
    p = run(cmd, text=True, input=text, capture_output=True, cwd=HERE)
    if p.returncode:
        raise RuntimeError(p.stderr[:2500])
    return p.stdout, p.stderr


def examples(name):
    if name == "sides":
        for c in (0,1):
            yield "both", [("i1",c)], "i32", 2
    elif name == "low":
        for f, rhs in (("same",7), ("odd",9), ("mixed",8), ("dead",8)):
            for c in (False,True):
                yield f, [("i1",int(c))], "i32", (7 if c or f=="dead" else rhs)&1
        for d in (1,2):
            for n in range(32):
                yield f"step{d}", [("index",n)], "i32", (7+n*d)&1
    else:
        for x in (-2147483648,-1,0,99,100,101,2147483647):
            for f, b in (("right99",99), ("left99",99), ("left100",100)):
                yield f, [("i32",x)], "i1", int(min(x,b)<100)
            for c in (0,1):
                yield "through_join", [("i32",x),("i1",c)], "i1", int(min(x,7 if c else 99)<100)
        for c in (0,1):
            for f in ("correlated","before_join"):
                yield f, [("i1",c)], "i1", 1


def test_module(name, text):
    """Insert a test driver AFTER running the analysis, so it sees no new constants."""
    code = [text.rstrip()[:-1], "func.func @check() -> i32 {", "%r0 = arith.constant 0 : i32"]
    for i,(fn,args,ty,want) in enumerate(examples(name),1):
        values,types = [],[]
        for j,(t,v) in enumerate(args):
            arg = f"%a{i}_{j}"
            code.append(f"{arg} = arith.constant {v} : {t}")
            values.append(arg)
            types.append(t)
        code.append(f"%v{i} = func.call @{fn}({','.join(values)}) : ({','.join(types)}) -> {ty}")
        code.append(f"%w{i} = arith.constant {want} : {ty}")
        code.append(f"%bad{i} = arith.cmpi ne, %v{i}, %w{i} : {ty}")
        code.append(f"%err{i} = arith.extui %bad{i} : i1 to i32")
        code.append(f"%r{i} = arith.addi %r{i-1}, %err{i} : i32")
    return "\n".join(code + [f"return %r{i} : i32","}","}"])


def check(bin_dir, probe, out):
    opt, runner = bin_dir/"mlir-opt", bin_dir/"mlir-runner"
    print(execute(opt,"--version")[0].splitlines()[1].strip())
    for name in ("low","minimum","sides"):
        src = (HERE/f"{name}.mlir").read_text()
        versions = {"original":src}
        if name=="low":
            versions["sccp"] = execute(opt,"--sccp",text=src)[0]
            assert versions["sccp"].count("arith.andi")==4
        for mode in (range(4) if name=="minimum" else [3]):
            body, facts = execute(probe,str(mode),name+".mlir")
            versions[f"mode{mode}"] = body
            changed = sum(" -> keep" not in s for s in facts.splitlines())
            print(name,mode,"changes",changed)
            print(facts.rstrip())
            if name=="sides":
                assert changed==1 and body.count("arith.andi")==1
                assert len(facts.splitlines())==1 and "residues=2" in facts
            else:
                assert changed == (4 if name=="low" else (0,1,3,4)[mode])
                op = "arith.andi" if name=="low" else "arith.cmpi slt"
                assert body.count(op) == 6-changed
        for suffix,body in versions.items():
            if suffix in ("mode3","sccp"):
                (out/f"{name}-{suffix}.mlir").write_text(body.rstrip()+"\n")
            ll = execute(opt, "--convert-scf-to-cf", "--convert-to-llvm",
                         "--reconcile-unrealized-casts",text=test_module(name,body))[0]
            result = execute(runner,"-e","check","--entry-point-result=i32",text=ll)[0].strip()
            print(name,suffix,"cases",len(list(examples(name))),"mismatches",result)
            assert result=="0"


def axis(tool,out):
    print("triton-opt",execute(tool,"--version")[0].strip().replace("\n"," "))
    _, notes = execute(tool,"groups.mlir","--test-print-alignment","-o","/dev/null")
    (out/"axis.txt").write_text(notes)
    for name in ("selected","joined"):
        match = re.search(r"=> contiguity = \[(\d+)\], divisibility = \[(\d+)\].*\n\s*%"+name+" = ",notes)
        assert match and match.groups()==("2","2")
        print(name,*match.groups())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bin",type=Path)
    p.add_argument("--probe",type=Path)
    p.add_argument("--triton",type=Path)
    a = p.parse_args()
    if bool(a.bin)!=bool(a.probe) or not (a.bin or a.triton):
        p.error("give --bin and --probe together, or --triton")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.bin:
        check(a.bin.resolve(),a.probe.resolve(),a.out)
    if a.triton:
        axis(a.triton.resolve(),a.out)
