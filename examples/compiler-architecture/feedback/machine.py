"""Small-step reference evaluator for a fixed program. No parser or native code needed."""
from dataclasses import dataclass

LIMIT = 1_000_000


def check(tags):
    if type(tags) is not str or len(tags) > LIMIT or any(ch not in "AB" for ch in tags):
        raise ValueError("expected a string of up to 1000000 A/B tags")


@dataclass(frozen=True)
class Main:
    pc: str
    i: int
    s: int
    r: int | None = None


@dataclass(frozen=True)
class Step:
    pc: str
    i: int
    s: int
    k: int | None = None


@dataclass(frozen=True)
class Stack:
    main: Main
    step: Step | None = None

    def __str__(self):
        m, f = self.main, self.step
        r = "" if m.r is None else f",{m.r}"
        text = f"{m.pc}({m.i},{m.s}{r})"
        if f is None:
            return text
        k = "" if f.k is None else f",{f.k}"
        return text + f" / {f.pc}({f.i},{f.s}{k})"


def head(i=0, s=0):
    return Stack(Main("M0", i, s))


def tick(tags, stack, events):
    """Return a fresh stack and the operation observed by the recorder."""
    m, f = stack.main, stack.step
    if f is None:
        if m.pc == "M0" and m.i < len(tags):
            return Stack(Main("M1", m.i, m.s), Step("S0", m.i, m.s)), "call"
        if m.pc == "M1" and m.r is not None:
            return head(m.i + 1, m.r), "advance"
        raise ValueError("not a running state")
    if f.pc == "S0":
        return Stack(m, Step("S1", f.i, f.s, 2 * f.i + 1)), "odd"
    if f.pc == "S1":
        events.append(f.i)
        return Stack(m, Step("S2", f.i, f.s, f.k)), "emit"
    if f.pc == "S2":
        target = tags[f.i]
        value = f.k if target == "A" else 3 * f.k
        return Stack(Main("M1", m.i, m.s, f.s + value)), target
    raise ValueError(f.pc)


def run(tags, stack, events, stop=None):
    """Run to completion, or stop at the named iteration's loop header."""
    while stack.main.pc != "M0" or stack.main.i < len(tags):
        if stack.main.pc == "M0" and stack.main.i == stop:
            break
        stack, _ = tick(tags, stack, events)
    return stack


def record(tags, stack, events):
    if stack.main.pc != "M0" or stack.main.i >= len(tags):
        raise ValueError("record a nonempty iteration at its header")
    history = []
    while True:
        stack, op = tick(tags, stack, events)
        history.append(op)
        if stack.main.pc == "M0":
            return stack, tuple(history)


def restore(exit_id, p, total):
    """Decode an explicit side exit. Tags and the event sink live outside the frames."""
    i = p - 1
    if exit_id == 1:
        return head(i, total)
    if exit_id == 2:
        return Stack(Main("M1", i, total), Step("S2", i, total, 2 * i + 1))
    raise ValueError("unknown side exit")


def reference(tags):
    check(tags)
    events = []
    result = run(tags, head(), events)
    return result.main.s, events
