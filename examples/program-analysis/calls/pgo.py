"""Optional Ubuntu LLVM 14 reference run. Keep raw profiles in a temp directory."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile


def experiment():
    with tempfile.TemporaryDirectory() as tmp:
        def run(*cmd, **env):
            return subprocess.run(cmd, check=True, cwd=tmp, text=True,
                                  stdout=subprocess.PIPE, env={**os.environ, **env}).stdout

        shutil.copyfile(Path(__file__).with_name("pick.c"), Path(tmp)/"pick.c")
        print(run("opt-14", "--version").splitlines()[0])
        run("clang-14", "-O0", "-Xclang", "-disable-O0-optnone", "-S",
            "-emit-llvm", "pick.c", "-o", "plain.ll")
        run("opt-14", "-passes=function(mem2reg),pgo-instr-gen,instrprof",
            "plain.ll", "-o", "train.bc")
        run("clang-14", "-fprofile-instr-generate", "train.bc", "-o", "train")
        print("training", run("./train", LLVM_PROFILE_FILE="pick.profraw").strip())
        run("llvm-profdata-14", "merge", "pick.profraw", "-o", "pick.profdata")
        report = run("llvm-profdata-14", "show", "--function=apply", "--ic-targets", "pick.profdata")
        for line in report.splitlines():
            if line.strip().startswith("["):
                print(line.strip())
        run("opt-14", "-passes=function(mem2reg),pgo-instr-use",
            "-pgo-test-profile-file=pick.profdata", "plain.ll", "-S", "-o", "used.ll")
        run("opt-14", "-passes=pgo-icall-prom", "-icp-max-prom=1",
            "used.ll", "-S", "-o", "final.ll")
        for name in ("used", "final"):
            text = (Path(tmp)/(name+".ll")).read_text()
            print(name)
            body = re.search(r"^define [^\n]*@apply\(.*?^\}", text, re.M | re.S).group()
            print(body)
            for key in re.findall(r"!prof (!\d+)", body):
                print(re.search("^"+key+r" = .+$", text, re.M).group())
        for name in ("plain", "final"):
            run("clang-14", name+".ll", "-o", name)
            values = [int(run("./"+name, *flags)) for flags in ((), ("shift",))]
            if values != [612, 992]:
                raise AssertionError((name, values))
            print(name, "train / shift", *values)


if __name__ == "__main__":
    experiment()
