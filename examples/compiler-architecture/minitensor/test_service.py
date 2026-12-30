"""Cross-check the deployed host, fresh processes, and failure paths."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import run
from tempfile import TemporaryDirectory

import mt
from reference.scalar import compare
from schedules import layer
from tensors import center


def invoke(service, op, data="", *, error=None):
    result = run(["./serve", op], cwd=service, env={"PATH": "/absent", "LC_ALL": "C"},
                 input=data, capture_output=True, text=True, timeout=10)
    if error:
        assert result.returncode == 1 and error in result.stderr, result
    else:
        assert result.returncode == 0, result
    return result.stdout


def ask(service, op, host, args):
    def tokens(value):
        if isinstance(value, (tuple, list)):
            for item in value:
                yield from tokens(item)
        else:
            yield str(value)

    m = len(args[0])
    text = f"{host} {m} " + " ".join(tokens(args)) + "\n"
    first, *lines = invoke(service, op, text).splitlines()
    values = []
    for line in lines:
        flat = list(map(float, line.split()))
        n = len(flat)//m
        assert n and len(flat) == n*m
        values.append([flat[i*n:(i+1)*n] for i in range(m)])
    return first, values


def differential(service):
    count = 0
    for m in range(2, 9):
        # Non-square weight, activation crossings, cancellation and rounding.
        spec = mt.TensorSpec((m, 3))
        linear = mt.trace(layer, [spec, mt.TensorSpec((3, 2)), mt.TensorSpec((2,))])
        rows = mt.trace(center, [spec])
        x = [[.1, -.2, .3], [2**24, 1, -2**24]] + [[i, -i, 3.] for i in range(2,m)]
        w = [[1., .5], [1., .125], [1., -.8]]
        for host in ("plan", "direct"):
            for bias in ([1.,2.], [-1.,4.], [-5.,0.]):
                tag, actual = ask(service, "linear", host, [x,w,bias])
                compare(linear.program.graph, actual, [linear.reference(x,w,bias)])
                assert tag == ("four " + str(m//2) if m%4 == 0 else "one " + str(2*m))
                count += 1
            tag, actual = ask(service, "center", host, [x])
            compare(rows.program.graph, actual, rows.reference(x))
            assert tag == ("four " + str(m//4) if m%4 == 0 else "one " + str(m))
            count += 1
    return count


def exercise(root):
    with TemporaryDirectory() as temp:
        service = Path(temp)/"isolated"
        copytree(root/"service", service)
        good = "four=1 checked=112 invalid=12 packs=1"
        assert good in invoke(service, "check")
        print(invoke(service, "history").strip())
        print("ordered reference:", differential(service))
        replacement = root/"alternative/model.so"
        assert replacement.read_bytes() != (service/"one/post.so").read_bytes()
        copyfile(replacement, service/"one/post.so")
        assert good in invoke(service, "check")
        print("rebind post (off):", differential(service))

        for file, before, after, reason in [
            ("linear.plan", "alloc C\n", "", "expected alloc"),
            ("linear.plan", "C b Y", "C b X", "expected call"),
            ("linear.plan", "free C", "free C\nfree C", "expected return"),
            ("center.plan", "return Z mu", "return mu Z", "expected return"),
            ("center.plan", "return Z mu\n", "", "expected return"),
            ("manifest.json", "ordered_f32", "other", "manifest mismatch")]:
            path = service/file
            original = path.read_text()
            path.write_text(original.replace(before, after))
            invoke(service, "check", error=reason)
            path.write_text(original)
        print("rejected: five bad plans and one manifest")
        optional = service/"four/dot.so"
        optional.unlink()
        for note in ("missing", "wrong graph"):
            if note == "wrong graph":
                copyfile(service/"one/dot.so", optional)
            out = invoke(service, "check")
            assert "four=0 checked=112 invalid=12 packs=0" in out
            print(note + ":", out.strip())
        required = service/"one/dot.so"
        required.unlink()
        invoke(service, "check", error="one/dot.so load")
        copyfile(service/"one/post.so", required)
        invoke(service, "check", error="one/dot.so graph")
        print("required missing / wrong graph: refused service")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    exercise(cli.parse_args().root)
