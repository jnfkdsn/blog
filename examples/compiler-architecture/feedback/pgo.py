"""Build from this directory. Keep raw profiles local and publish readable records."""
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

OUT = Path("runs/pgo")
CLANG = ["clang-14", "-O2"]
SOURCE = ["calls.c", "requests.c"]


def output(*args):
    return run(args, check=True, capture_output=True, text=True).stdout


def use(folder, target):
    raw, profile = folder / "data.profraw", folder / "data.profdata"
    print("training", target)
    recorded = run([folder / "train", target], check=True, capture_output=True, text=True,
                   env=dict(os.environ, LLVM_PROFILE_FILE=str(raw)))
    print(recorded.stdout, end="")
    run(["llvm-profdata-14", "merge", raw, "-o", profile], check=True)
    print(output("llvm-profdata-14", "show", "-ic-targets", "-counts",
                 "-function=score", profile), end="")

    flags = [*CLANG, f"-fprofile-use={profile}"]
    name = "hot-" + target.lower()
    # Dump a single pass separately. Filtering the dump can also filter textual IR.
    dump = run([*flags, "-mllvm", "-print-after=pgo-icall-prom", "-mllvm",
                "-filter-print-funcs=score", "-S", "-emit-llvm", "calls.c", "-o", os.devnull],
               text=True, check=True, capture_output=True)
    if "PGOIndirectCallPromotion" not in dump.stderr:
        raise RuntimeError(dump.stderr or "missing pass dump")
    (OUT / (name + "-promotion.txt")).write_text(dump.stderr)
    run([*flags, "-S", "-emit-llvm", "calls.c", "-o", OUT / (name + ".ll")], check=True)
    assembly = output(*flags, "-S", "calls.c", "-o", "-")
    (OUT / (name + "-x86.txt")).write_text(assembly)
    # Link that exact assembly for score with the separately compiled driver.
    (folder / "score.s").write_text(assembly)
    run([*flags, "-c", "requests.c", "-o", folder / "driver.o"], check=True)
    run([*CLANG, folder / "driver.o", folder / "score.s", "-o", folder / "check"], check=True)
    for traffic in "AB":
        print("run", name, output(folder / "check", traffic), end="")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(output("clang-14", "--version").splitlines()[0])
    run([*CLANG, "-S", "-emit-llvm", "calls.c", "-o", OUT / "plain.ll"], check=True)
    run([*CLANG, "-fprofile-generate", "-S", "-emit-llvm", "calls.c",
         "-o", OUT / "instrumented.ll"], check=True)
    for target in "AB":
        with TemporaryDirectory() as name:
            folder = Path(name)
            run([*CLANG, "-fprofile-generate", *SOURCE, "-o", folder / "train"], check=True)
            use(folder, target)
