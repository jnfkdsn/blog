"""Generate, build, then run the C client from a two-file directory on Linux."""
import argparse
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from generate import emit

ROOT = Path(__file__).resolve().parent


def build(root):
    code = emit()
    (root / "calls.inc").write_text(code)
    deploy = root / "deploy"
    deploy.mkdir()
    cc = ["cc", "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    run(cc + ["-I", root, "-fPIC", "-shared", "-Wl,-z,defs", ROOT / "pair.c",
              "-o", deploy / "pair.so"], check=True)
    run(cc + [ROOT / "client.c", "-ldl", "-o", deploy / "client"], check=True)
    report = []
    for file in ("client", "pair.so"):
        dynamic = run(["readelf", "-d", deploy / file], check=True, text=True,
                      capture_output=True).stdout
        report += [file] + [s.split("Shared library: ")[-1] for s in dynamic.splitlines()
                            if "(NEEDED)" in s]
    syms = run(["nm", "-D", "--defined-only", deploy / "pair.so"], check=True,
               capture_output=True, text=True).stdout
    report += ["export " + s.split()[-1] for s in syms.splitlines()]
    assert "export pair_v1" in report
    for obj, sym, status in [("./missing.so", "pair_v1", 3), ("./pair.so", "pair_v2", 4),
                             ("./pair.so", "pair_v1", 0)]:
        r = run(["./client", obj, sym], cwd=deploy, text=True, env={"PATH": "/nonexistent"},
                capture_output=True)
        assert r.returncode == status, r.stderr
        report.append(f"{obj} {sym} exit={status}")
        if status:
            assert not r.stdout
        else:
            report.append(r.stdout.strip())
    return "\n".join(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, help="retain generated calls and deployment directory")
    dst = cli.parse_args().build
    if dst:
        dst.mkdir(parents=True, exist_ok=False)
        print(build(dst.resolve()))
    else:
        with TemporaryDirectory() as temp:
            print(build(Path(temp)))
