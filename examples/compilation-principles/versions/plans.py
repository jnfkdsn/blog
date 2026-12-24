"""Choose a legal two-pass schedule and emit one C function. No external packages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    pair: bool
    save: bool
    width: int | None = None

    def __post_init__(self):
        if self.width is not None and (
            type(self.width) is not int or not 0 < self.width <= 2**31 - 1
        ):
            raise ValueError("bad specialization width")
        if type(self.pair) is not bool or type(self.save) is not bool:
            raise TypeError("plan flags must be boolean")

    @property
    def name(self):
        kind = "all" if self.width is None else f"p{self.width}"
        return f"row_{kind}_{'save' if self.save else 'redo'}_{'yt' if self.pair else 'y'}"

    def accepts(self, x, b):
        return self.width is None or (
            x.n == self.width and x.row == x.n and x.col == b.col == 1
        )


def choose(signature, readable, width=None):
    if signature not in ("y", "yt", "ty") or type(readable) is not bool:
        raise ValueError("unsupported output contract")
    # The same factor M*N multiplies each candidate's evaluation count.
    legal = [Plan(len(signature) == 2, False, width)]
    if readable:
        legal.append(Plan(len(signature) == 2, True, width))
    return min(legal, key=lambda p: 1 if p.save else 2)


def emit(plan):
    fixed = plan.width is not None
    bound = str(plan.width) if fixed else "n"
    check = f"n != {bound} || rs != n || cs != 1 || bs != 1" if fixed else "!n"
    expr = f"x[i*{bound}+j] + b[j]" if fixed else "x[i*rs+j*cs] + b[j*bs]"
    dest = "t" if plan.pair else "y"
    produce = [f"float v = {expr};"]
    if plan.save:
        produce.append(f"{dest}[p+j] = v;")
    produce.append("if (j == 0 || v > high) high = v;")
    read = f"{dest}[p+j]" if plan.save else expr
    finish = [f"float v = {read};"]
    if plan.pair and not plan.save:
        finish.append("t[p+j] = v;")
    finish.append("y[p+j] = v - high;")
    pad = "\n            "
    return f"""#include <stddef.h>
int {plan.name}(size_t m, size_t n, size_t rs, size_t cs, size_t bs,
        const float *restrict x, const float *restrict b,
        float *restrict y, float *restrict t) {{
    if ({check}) return 1;
    for (size_t i = 0; i < m; ++i) {{
        size_t p = i*{bound};
        float high = 0;
        for (size_t j = 0; j < {bound}; ++j) {{
            {pad.join(produce)}
        }}
        for (size_t j = 0; j < {bound}; ++j) {{
            {pad.join(finish)}
        }}
    }}
    return 0;
}}
"""


if __name__ == "__main__":
    for signature in ("y", "yt", "ty"):
        for readable in (True, False):
            print(signature, "readable", readable, choose(signature, readable, 17).name)
    print(emit(choose("ty", True, 17)), end="")
