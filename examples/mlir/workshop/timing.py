"""Optional end-to-end CPU comparison for the two unmarked workshop objects."""
from statistics import median

from frontend import HERE
from native import CheckError, run
from views import crossings, reference


def measure(root, names, n, program=None):
    t = crossings(n)[0]
    src = t["blocks"][0]
    if program is None:
        answer, dst = max([2] + src[1:n+1]), src
    else:
        ref, = reference(program, [t], seeds=(-177,))
        if ref["status"] or ref["events"] or ref["blocks"][0] != src:
            raise CheckError("计时只支持成功、无事件、只读输入的内置正例")
        answer, dst = ref["slot"], ref["blocks"][1]
    repeat = max(100, 4000000 // n)
    stdin = f"{n} {repeat} {answer}\n" + "".join(f"{x} {y}\n" for x, y in zip(src, dst))
    (root / "timing-input.txt").write_text(stdin)
    for name in names:
        folder = root / name
        flags = ["-DPEAK"] if program is None else []
        run(["cc", "-O2", "-std=c11", "-no-pie", *flags, HERE / "host/timing.c",
             HERE.parent / "ir-construction/src/runtime.c", folder / "program.o",
             "-o", folder / "time"])
    deltas = []
    with (root / "timing.tsv").open("w") as log:
        print("pair\torder\tname\tn\tcalls\tns", file=log)
        for pair in range(10):
            per_call = {}
            for k, name in enumerate(names if pair % 2 == 0 else reversed(names)):
                elapsed = run([root / name / "time"], stdin).strip()
                if not elapsed.isdigit() or int(elapsed) <= 0:
                    raise CheckError("没有得到正的耗时")
                print(pair, k, name, n, repeat, elapsed, sep="\t", file=log)
                per_call[name] = int(elapsed) / repeat
            deltas.append(per_call[names[0]] - per_call[names[1]])
    print(f"n={n}，每批 {repeat} 次热调用，{names[0]} − {names[1]}，单位 ns/次")
    print("各对差值", *(f"{x:.2f}" for x in deltas))
    print(f"配对差值的中位数 {median(deltas):.2f}，只适用于本次条件。")
