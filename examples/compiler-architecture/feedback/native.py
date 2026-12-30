"""Record one iteration, specialize its target, compile and call an OSR entry on Linux."""
import ctypes as ct
from pathlib import Path
from subprocess import run as command
from tempfile import TemporaryDirectory
from machine import check, head, record, reference, restore, run

I = ct.c_int64
Emit = ct.CFUNCTYPE(None, I)


class Snapshot(ct.Structure):
    _fields_ = [("p", I), ("total", I)]


def generate(history, guard):
    # Recognize just this closed trace shape. The call disappears after inlining.
    match history:
        case ("call", "odd", "emit", ("A" | "B") as target, "advance"):
            pass
        case _:
            raise ValueError("unsupported trace")
    exit_id = {"before": 1, "after": 2}[guard]
    value = "k" if target == "A" else "3 * k"
    test = f"""if (tags[i] != '{target}' || i == force) {{
      out->p = p;
      out->total = s;
      return {exit_id};
    }}"""
    # Hoisting this check is legal because the tag table is immutable.
    body = [test, "emit(i);"] if guard == "before" else ["emit(i);", test]
    return f"""#include <stdint.h>
typedef int64_t I;
typedef struct {{ I p, total; }} Snapshot;
int trace(I i, I s, I n, const unsigned char *tags,
          void (*emit)(I), I force, Snapshot *out) {{
  while (i < n) {{
    I p = i + 1;
    {body[0]}
    {body[1]}
    I k = 2 * i + 1;
    s += {value};
    i = p;
  }}
  out->p = n;
  out->total = s;
  return 0;
}}
"""


def build(folder, history, guard):
    src = generate(history, guard)
    stem = f"{history[3]}-{guard}"
    path = Path(folder).resolve()
    source = path / (stem + ".c")
    so = path / (stem + ".so")
    if source.exists() or so.exists():
        raise FileExistsError("build once per variant in a fresh directory")
    source.write_text(src)
    command(["clang-14", "-O2", "-shared", "-fPIC", source, "-o", so], check=True)
    fn = ct.CDLL(str(so)).trace
    fn.argtypes = [I, I, I, ct.c_char_p, Emit, I, ct.POINTER(Snapshot)]
    fn.restype = ct.c_int
    return fn


def enter(fn, tags, stack, events, force=-1):
    check(tags)
    m = stack.main
    if (type(events) is not list or type(m.i) is not int or stack != head(m.i, m.s)
            or not 0 <= m.i <= len(tags) or len(events) != m.i):
        raise ValueError("OSR requires a loop header and its prefix")
    if not (type(m.s) is int and 0 <= m.s <= 3 * m.i**2):
        raise ValueError("accumulator out of range")
    if type(force) is not int or not -1 <= force < len(tags):
        raise ValueError("invalid forced exit")
    snap = Snapshot()
    exit_id = fn(m.i, m.s, len(tags), tags.encode("ascii"),
                 Emit(events.append), force, ct.byref(snap))
    if exit_id == 0:
        return head(snap.p, snap.total), None
    return restore(exit_id, snap.p, snap.total), (exit_id, snap.p, snap.total)


def demo(tags, guard, warm=2):
    """Count header visits from 1. Record on visit warm, enter on the next visit."""
    check(tags)
    if type(warm) is not int or not 1 <= warm < len(tags):
        raise ValueError("need a recording iteration and a following iteration")
    events = []
    at = run(tags, head(), events, stop=warm - 1)
    at, history = record(tags, at, events)
    print(tags, guard, history)
    print("enter", at, events)
    with TemporaryDirectory() as folder:
        fn = build(folder, history, guard)
        at, snapshot = enter(fn, tags, at, events)
    print("native", snapshot, "->", at, events)
    at = run(tags, at, events)
    print("done", at.main.s, events)
    assert (at.main.s, events) == reference(tags)


if __name__ == "__main__":
    for guard in ("before", "after"):
        demo("AAABA", guard)
    demo("AAAAA", "after")
