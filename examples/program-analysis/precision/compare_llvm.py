"""Optional. Query LLVM 14 on every independent pair in the same order."""
from pathlib import Path
from shlex import split
from subprocess import check_output, check_call
from tempfile import TemporaryDirectory
from rules import combined
from search import cases, certify, grammar, stages, sound, count
from support import Bits


def reference(data):
    options = split(check_output(["llvm-config-14", "--cxxflags", "--ldflags",
                                  "--libs", "support", "--system-libs"], text=True))
    text = "".join(f"{a.zero} {a.one} {b.zero} {b.one}\n" for a,b,_ in data)
    with TemporaryDirectory() as folder:
        exe = str(Path(folder)/"compare")
        check_call(["clang++-14", str(Path(__file__).with_name("probe.cpp")), *options, "-o", exe])
        rows = check_output([exe], input=text, text=True).splitlines()
    print(rows[0])
    if len(rows) != len(data)+1:
        raise ValueError("incomplete response")
    return [Bits(*map(int, row.split())) for row in rows[1:]]


def report():
    data = list(cases())
    ref = reference(data)
    print("pairs", len(data), "known", sum(count(x.zero|x.one) for x in ref))
    bank = certify(data, grammar())
    for label, _, chosen, _ in stages(bank):
        ties = more = fewer = neither = 0
        for (a,b,goal), baseline in zip(data, ref):
            result = combined(chosen, a, b)
            if not sound(baseline, goal) or not sound(result, goal):
                raise AssertionError((a,b,goal,baseline,result))
            both = result.meet(baseline)
            if baseline == result:
                ties += 1
            elif both == result:
                more += 1
            elif both == baseline:
                fewer += 1
            else:
                neither += 1
        print(label, "equal", ties, "strictly more", more, "strictly less", fewer,
              "incomparable", neither)


if __name__ == "__main__":
    report()
