"""Ch. 9. Two independent transitions and an observer of their proposed relation.

Commands are mathematical integers (add) or 'read'. Python integers are unbounded
in the model. Only a read emits an integer. Input is fixed for the whole run.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Plain:
    pc: int
    n: int


@dataclass(frozen=True)
class Split:
    pc: int
    base: int
    delta: int
    phase: str = "ready"


def plain_step(s, commands):
    op = commands[s.pc]
    if op == "read":
        return Plain(s.pc + 1, s.n), (s.n,)
    if type(op) is int:
        return Plain(s.pc + 1, s.n + op), ()
    raise ValueError(op)


def split_step(t, commands, fault=None):
    """One concrete step. A pending merge runs even after the last command."""
    if finished(t, commands, fault):
        raise ValueError("no transition from a terminal state")
    if t.phase == "merge":
        if fault == "spin":
            return t, ()
        return replace(t, base=t.base + t.delta, phase="clear"), ()
    if t.phase == "clear":
        return replace(t, delta=t.delta if fault == "stale" else 0, phase="ready"), ()
    if t.phase != "ready":
        raise ValueError(t.phase)
    op = commands[t.pc]
    if op == "read":
        return replace(t, pc=t.pc + 1), (t.base + t.delta,)
    if type(op) is int:
        d = t.delta + op
        return Split(t.pc + 1, t.base, d, "merge" if abs(d) >= 4 else "ready"), ()
    raise ValueError(op)


def represented(t):
    # During clear, the new base already includes the pending delta.
    return t.base if t.phase == "clear" else t.base + t.delta


def related(s, t):
    return s.pc == t.pc and s.n == represented(t)


def rank(t):
    return {"ready": 0, "merge": 2, "clear": 1}[t.phase]


def finished(t, commands, fault=None):
    if fault not in (None, "stale", "spin", "early"):
        raise ValueError(fault)
    # The early-stop bug discards exactly one final read, even on a one-item input.
    omitted = fault == "early" and t.pc + 1 == len(commands) and commands[t.pc] == "read"
    return t.phase == "ready" and (t.pc == len(commands) or omitted)


def direct(initial, commands):
    s, events = Plain(0, initial), ()
    while s.pc < len(commands):
        s, out = plain_step(s, commands)
        events += out
    return events


def audit(initial, commands, fault=None):
    """Match each concrete step with one or zero abstract steps.

    Keep running after the first violation to distinguish a broken argument from
    an actual observable difference. The choice of matches is a proof proposal.
    """
    s, t = Plain(0, initial), Split(0, initial, 0)
    rows, seen = [], set()

    def snapshot(action, steps, obs_s, obs_t, descends):
        return dict(action=action, steps=steps, pc_s=s.pc, pc_t=t.pc,
                    n=s.n, base=t.base, delta=t.delta, phase=t.phase,
                    rank=rank(t), relation=related(s, t), progress=descends,
                    out_s=list(obs_s), out_t=list(obs_t))

    rows.append(snapshot("start", 0, (), (), True))
    while not finished(t, commands, fault):
        if t in seen:
            # The only cycle in these machines is the silent self-loop at merge.
            return rows, "diverge"
        seen.add(t)
        before = t
        if t.phase == "ready":
            op = commands[t.pc]
            action = "read" if op == "read" else f"add {op}"
            s, obs_s = plain_step(s, commands)
            steps = 1
        else:
            action = t.phase
            steps, obs_s = 0, ()
        t, obs_t = split_step(t, commands, fault)
        rows.append(snapshot(action, steps, obs_s, obs_t, steps > 0 or rank(t) < rank(before)))
    if s.pc != len(commands):
        # There is only one possible suffix here: A must still emit a read.
        if commands[s.pc] != "read" or s.pc + 1 != len(commands):
            raise AssertionError("unexpected unmatched suffix")
        rows[-1]["terminal_mismatch"] = True
    return rows, "done"


def violations(rows):
    """Use the exact labels of the matched paths, not just their lengths."""
    for i, row in enumerate(rows):
        if not row["relation"]:
            yield i, "relation"
        if not row["progress"]:
            yield i, "rank"
        if row["out_s"] != row["out_t"]:
            yield i, "events"
        if row.get("terminal_mismatch"):
            yield i, "terminal"


def observe_split(initial, commands, fault=None):
    """Run the implementation alone. No relation, rank or abstract state here."""
    t, events, seen = Split(0, initial, 0), (), set()
    while not finished(t, commands, fault):
        if t in seen:
            return events, "diverge"
        seen.add(t)
        t, out = split_step(t, commands, fault)
        events += out
    return events, "done"
