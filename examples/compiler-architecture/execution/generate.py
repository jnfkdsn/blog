"""Specialize the verified PAIR control stream, preserving logical PCs."""
from plan import PAIR, verify

# This backend recognizes just one interface and a short vocabulary.
# The verifier also understands single-output programs and post!.
LOWER = {("alloc", "c"): "bind_c", ("dot", "a", "w", "c"): "dot",
         ("alloc", "y"): "bind_y", ("post", "c", "b", "y"): "post",
         ("return", "c", "y"): "deliver"}


def emit():
    verify(PAIR)
    names = [LOWER[ins] for ins in PAIR]
    assert names == ["bind_c", "dot", "bind_y", "post", "deliver"]

    def function(name, indices):
        lines = [f"static int {name}(Frame *f) {{", "    int rc;"]
        for i in indices:
            lines.append(f"    f->r->pc = {i};")
            lines.append(f"    if ((rc = {names[i]}(f))) return rc;")
        return "\n".join(lines + ["    return 0;", "}"])

    def program(name, rows):
        return f"static const Step {name}[] = {{" + ", ".join(
            "{" + str(i) + ", " + op + "}" for i, op in rows) + "};"

    return "\n\n".join([function("direct", range(5)), function("region", range(1, 4)),
                        program("plan", enumerate(names)),
                        program("mixed", [(0, names[0]), (1, "region"), (4, names[4])])]) + "\n"


if __name__ == "__main__":
    print(emit(), end="")
