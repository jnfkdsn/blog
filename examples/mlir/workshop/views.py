"""An invocation owns blocks. A view names one of them, even across repeated calls."""
from contextlib import contextmanager
import signal
from types import SimpleNamespace

from frontend import MAX, MIN, tree
from native import CheckError

MAX_CELLS = 1 << 20
SEEDS = (-177, 503)


def trial(name, blocks, a, b, n, repeat=1):
    return dict(name=name, blocks=blocks, a=a, b=b, n=n, repeat=repeat)


def validate(t):
    def integer(x):
        return type(x) is int and MIN <= x <= MAX

    if not isinstance(t, dict) or set(t) != {"name", "blocks", "a", "b", "n", "repeat"}:
        raise CheckError("调用必须包含 name、blocks、a、b、n 和 repeat")
    if not isinstance(t["name"], str) or not t["name"].strip() or not integer(t["n"]):
        raise CheckError("调用名应当非空，n 应为 i32")
    if not integer(t["repeat"]) or not 1 <= t["repeat"] <= 16:
        raise CheckError("repeat 应在 1 到 16 之间")
    blocks = t["blocks"]
    if not isinstance(blocks, list) or len(blocks) not in (1, 2):
        raise CheckError("需要一块或两块底层存储")
    for block in blocks:
        if not isinstance(block, list) or len(block) > MAX_CELLS or not all(map(integer, block)):
            raise CheckError("每块至多容纳 1048576 个 i32")
    for key in ("a", "b"):
        spec = t[key]
        if not isinstance(spec, list) or len(spec) != 3 or not all(map(integer, spec)):
            raise CheckError(f"{key} 需要 [块编号, 起点, 长度]")
        ident, start, size = spec
        if (not 0 <= ident < len(blocks) or min(start, size) < 0 or
                start + size > len(blocks[ident])):
            raise CheckError(f"宿主拒绝 {key}={spec}，视图超出分配或元数据无效")


def trials():
    def shared(name, a, b, repeat=1):
        return trial(name, [[2, 9, 7, 0]], [0, a, 3], [0, b, 3], 3, repeat)

    def fault(name, alen, blen):
        return trial(name, [[2, MAX, 7, 0]], [0, 0, alen], [0, 2, blen], 2)

    cases = [
        shared("forward", 0, 1), shared("reverse", 1, 0), shared("same", 0, 0),
        shared("reuse", 0, 0, 2),
        trial("split", [[2, 9, 7, 0, 0, 0]], [0, 0, 3], [0, 3, 3], 3),
        trial("tail", [[99, 2, 18, 40, -5], [8, 0, 0, 0, 23, 11]],
              [0, 1, 3], [1, 1, 4], 3),
        trial("zero", [[]], [0, 0, 0], [0, 0, 0], 0),
        trial("idle", [[7], [44, 9, 23]], [0, 0, 1], [1, 1, 2], 0),
        trial("negative", [[], []], [0, 0, 0], [1, 0, 0], MIN),
        trial("empty", [[4], []], [0, 1, 0], [1, 0, 0], 1),
        trial("single", [[MIN], [31]], [0, 0, 1], [1, 0, 1], 1),
        fault("short-b", 2, 1), fault("full", 2, 2), fault("short-a", 1, 2),
    ]
    return {t["name"]: t for t in cases}


def crossings(length, *, check_pair=False):
    """Change paths, then change only the data. No trial is sent to the compiler."""
    def wide(name, n, offset):
        src = [987] + [(i * 13 + offset) % 91 - 37 for i in range(n)] + [-76, 37, 17]
        return trial(name, [src, src.copy()], [0, 1, n], [1, 2, n + 1], n)
    first = wide("wide", length, 0)
    # Keep offsets, lengths, n and all input values fixed. Change only the allocation of b.
    alias = trial("overlap", first["blocks"], first["a"], [0, 2, length + 1], length)
    changed = wide("changed", length, 17)
    if check_pair:
        # Exercise the cap inside the required tensor route, including the last lane.
        src = changed["blocks"][0]
        src[1:3] = [MAX, MAX - 1]
        if length > 2:
            src[length] = MAX
    return [first, alias, wide("longer", length + 1, 11), changed]


@contextmanager
def source_limit(seconds=5):
    # v3 introduces user-supplied while loops. A timeout has no language-level status.
    def stop(*_):
        raise CheckError("源解释器超时，未取得执行结论")
    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def execute(program, t, blocks):
    def view(spec):
        ident, start, length = spec
        return SimpleNamespace(cells=blocks[ident], start=start, length=length)
    value, events = tree.run(program.code, view(t["a"]), view(t["b"]), t["n"],
                             functions=program.functions)
    if len(events) > 64:
        raise CheckError(f"{t['name']} 超过一次调用 64 条事件的观测上限")
    return value, events


def reference(program, suite, seeds=SEEDS):
    for t in suite:
        validate(t)
    rows = []
    for seed in seeds:
        for t in suite:
            # Copy once per physical block, never per view. Repeated calls see earlier writes.
            blocks = [b.copy() for b in t["blocks"]]
            for i in range(t["repeat"]):
                with source_limit():
                    value, events = execute(program, t, blocks)
                status = {"overflow": 1, "bounds": 2}.get(value, 0)
                rows.append(dict(name=t["name"], call=i+1, seed=seed, status=status,
                                 slot=seed if status else value, events=events,
                                 blocks=[b.copy() for b in blocks]))
    return rows


def walk(program):
    """Record the real tree interpreter's accesses with shared and frozen inputs."""
    class Cells(list):
        def __getitem__(self, pos):
            value = super().__getitem__(pos)
            operations.append(("read", pos, value))
            return value

        def __setitem__(self, pos, value):
            super().__setitem__(pos, value)
            operations.append(("write", pos, value, self.copy()))

    traces = []
    for name in ("forward", "same", "reverse"):
        t = trials()[name]
        item = dict(name=name, initial=t["blocks"][0], a=t["a"][1], b=t["b"][1])
        for mode in ("sequential", "snapshot"):
            operations = []
            data = [Cells(item["initial"])]
            case = t
            if mode == "snapshot":
                data.append(Cells(item["initial"]))
                case = dict(t, a=[1, *t["a"][1:]])
            value, events = execute(program, case, data)
            if (value, events) != (3, []) or [op[0] for op in operations] != ["read", "write"] * 3:
                raise CheckError("图只对应一轮各读写一次的 sweep")
            item[mode] = [dict(read=r[1], value=r[2], write=w[1], result=w[2], cells=w[3])
                          for r, w in zip(operations[::2], operations[1::2])]
        traces.append(item)
    return traces
