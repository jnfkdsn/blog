"""Changes that propagate against the direction of a call, or through a sibling."""
import paths

SHARED = """func.func private @shared(%x: i32) -> i32 {
  %s = my.clamp %x bounds(-4, 99) : i32
  return %s : i32
}
"""
IDENTITY = """func.func private @id(%x: i32) -> i32 {
  return %x : i32
}
"""


def caller(name, target, seed=None, capped=False):
    arg = "%x" if seed is None else "%p"
    code = f"func.func @{name}(%x: i32) -> i1 {{\n"
    if seed is not None:
        code += f"  %p = arith.constant {seed} : i32\n"
    code += f"  %v = func.call @{target}({arg}) : (i32) -> i32\n"
    if capped:
        code += "  %c = my.clamp %v bounds(0, 7) : i32\n"
    return code + f"""  %t = arith.constant 100 : i32
  %ok = arith.cmpi slt, {'%c' if capped else '%v'}, %t : i32
  return %ok : i1
}}
"""


def components():
    users = "".join(caller("use" + str(i), "shared") for i in range(8))
    return {
        "local": paths.case("local", 99, 100),
        "shared": SHARED + users + caller("capped", "shared", capped=True),
        "siblings": IDENTITY + caller("small", "id", 20) + caller("other", "id", 20),
    }


def solve(text):
    code, result = paths.decide(text, "facts")
    return result, code


def test():
    old = components()
    cached, code = solve("".join(old.values()))
    assert len(cached) == sum(cached.values()) == 12
    yield "old.mlir", code
    lines = ["edit tested changed stale_if_recheck_only_edited_function"]
    for group, change, expected in [
        ("local", ("99)", "100)"), {"local"}),
        ("shared", ("99)", "100)"), {"use" + str(i) for i in range(8)}),
        ("siblings", ("@other(%x: i32) -> i1 {\n  %p = arith.constant 20",
                      "@other(%x: i32) -> i1 {\n  %p = arith.constant 120"), {"small", "other"}),
    ]:
        new = old.copy()
        assert new[group].count(change[0]) == 1
        new[group] = new[group].replace(*change)
        whole, code = solve("".join(new.values()))
        part, _ = solve(new[group])
        assert (cached | part) == whole
        diff = {k for k, v in whole.items() if cached[k] != v}
        assert diff == expected
        edited = {"local": "local", "shared": "shared", "siblings": "other"}[group]
        stale = ",".join(sorted(diff - {edited})) or "-"
        lines.append(f"{group} {len(part)} {len(diff)} {stale}")
        yield group + "-new.mlir", code
    yield "impact.txt", "\n".join(lines) + "\n"


if __name__ == "__main__":
    paths.prepare()
    for name, result in test():
        (paths.OBS / name).write_text(result)
    print(result, end="")
