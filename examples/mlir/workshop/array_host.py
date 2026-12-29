"""Serialize by allocation, then compare the entire visible state after every call."""
from native import CheckError, dump, link_object, run
from views import SEEDS, validate


def encode(suite):
    lines = []
    for seed in SEEDS:
        for t in suite:
            validate(t)
            fields = [len(t["blocks"])]
            for block in t["blocks"]:
                fields.extend((len(block), *block))
            fields.extend((*t["a"], *t["b"], t["n"], seed, t["repeat"]))
            lines.append(" ".join(map(str, fields)))
    return "\n".join(lines) + "\n"


def decode(line, expected):
    try:
        status, slot, marks, path, count, *rest = map(int, line.split())
    except ValueError as e:
        raise CheckError(f"宿主输出格式不完整 {line[:90]}") from e
    if count not in range(65) or len(rest) != count + sum(map(len, expected["blocks"])):
        raise CheckError("事件数或存储大小与本次调用不相符")
    cursor = count
    blocks = []
    for original in expected["blocks"]:
        blocks.append(rest[cursor:cursor + len(original)])
        cursor += len(original)
    return dict(status=status, slot=slot, events=rest[:count], blocks=blocks, marks=marks, path=path)


def compare(expected, actual, traced, require_paths):
    if len(expected) != len(actual):
        raise CheckError(f"应有 {len(expected)} 次调用，实收 {len(actual)} 行")
    for e, got in zip(expected, actual):
        label = f"{e['name']} 第 {e['call']} 次，槽初值 {e['seed']}"
        for field in ("status", "slot", "events"):
            if e[field] != got[field]:
                raise CheckError(f"{label} / {field} 应为 {e[field]}，实际 {got[field]}")
        for j, (want, block) in enumerate(zip(e["blocks"], got["blocks"])):
            for i, (x, y) in enumerate(zip(want, block)):
                if x != y:
                    raise CheckError(f"{label} / blocks[{j}][{i}] 应为 {x}，实际 {y}")
        if traced:
            if got["marks"] != 1 or got["path"] not in (1, 2):
                raise CheckError(f"{label} / 诊断版本需要恰好一次实现入口标记 1 或 2")
        elif got["marks"] != 0:
            raise CheckError(f"{label} / 无标记版本调用了 ws_path")
    if require_paths:
        target = {"wide": 2, "overlap": 1, "longer": 2, "changed": 2}
        for seed in SEEDS:
            seen = [(e["name"], a["path"]) for e, a in zip(expected, actual)
                    if e["seed"] == seed and e["name"] in target]
            if seen != list(target.items()):
                raise CheckError(f"行为相符，未观察到指定的路径切换。实际 {seen}，要求 {list(target.items())}")


def collect(stdout, expected, grouped):
    # The single-threaded group probe writes its markers before each result row.
    rows, chunks = [], []
    for line in stdout.splitlines():
        if grouped and line.startswith("chunk "):
            try:
                start, size = map(int, line.split()[1:])
            except ValueError as e:
                raise CheckError("分组记录需要起点和有效元素数") from e
            chunks.append([start, size])
            continue
        if len(rows) >= len(expected):
            raise CheckError("宿主报告了额外的调用")
        e = expected[len(rows)]
        row = decode(line, e)
        row.update(name=e["name"], call=e["call"], seed=e["seed"])
        if grouped:
            row["chunks"], chunks = chunks, []
        rows.append(row)
    if chunks:
        raise CheckError("最后一组记录缺少调用结果")
    return rows


def observe(obj, folder, suite, expected, *, traced=False, require_paths=False, grouped=False):
    inputs = encode(suite)
    link_object(obj, folder, "ws_array", "groups.c" if grouped else "arrays.c")
    (folder / "inputs.txt").write_text(inputs, encoding="utf-8")
    dump(folder / "expected.json", expected)
    stdout = run([folder / "call"], inputs, folder / "call.log")
    (folder / "actual.txt").write_text(stdout, encoding="utf-8")
    actual = collect(stdout, expected, grouped)
    dump(folder / "actual.json", actual)
    compare(expected, actual, traced, require_paths)
    if traced:
        subset = actual[:4] if require_paths else actual
        paths = [f"{r['name']}={r['path']}" for r in subset if r["seed"] == SEEDS[0]]
        print("  首组标记", " ".join(paths))
    print(f"  {folder.name}: {len(expected)} 次调用相符")
    return actual
