"""An observer of the pipeline. No pipeline control logic in the reference ISA."""

from copy import copy
from dataclasses import dataclass

from cores.pipeline import Pipeline
from platform32 import State
from spec.reference import step


def probe_access(ref):
    # Ask the reference what the next instruction would access if the port succeeded.
    clone = copy(ref)
    clone.x, clone.mem = ref.x.copy(), ref.mem.copy()
    return step(clone).access


@dataclass
class Run:
    trace: list
    state: State
    status: str

    @property
    def last_commit(self):
        return next(
            (r.cycle for r in reversed(self.trace) if r.event and r.event.status == "commit"), 0
        )


def check(image, waits=((0, 0),), fail=None, limit=10000, one_port=False, core=Pipeline):
    if limit < 1:
        raise ValueError("positive observation window required")
    ref = State(image)
    cpu = core(image, waits, fail, one_port)
    trace = []
    pending = completed = None
    killed = set()
    last = 0

    def require(ok, why):
        if not ok:
            raise AssertionError(why)

    for cycle in range(1, limit + 1):
        old = cpu.slots
        try:
            # An M response consumes a transaction number one edge before W.
            # A failure is also counted here, then terminates without retiring.
            require(
                cpu.bus.tx == ref.accesses + int(completed is not None),
                "response count vs committed accesses",
            )
            r = cpu.tick()
            trace.append(r)
            f, d, x, m, w = r.slots
            ids = [i for i in r.slots if i is not None]
            require(ids == sorted(set(ids), reverse=True), "slot order or duplicate ID")
            require(not killed.intersection(ids), "a killed ID reappeared")
            require(all(i > last for i in ids), "retired ID in flight again")
            killed.update(r.kill)
            require((w is not None) == (r.event is not None), "W event missing or spurious")
            if completed is not None:
                require(w == completed[0], "reply without matching W")
            if r.event:
                exp = step(ref, fail)
                require(r.event == exp, f"expected {exp}, saw {r.event}")
                if exp.access or exp.status == "response":
                    require(
                        completed == (w, exp.access, exp.status == "response"),
                        "W lacks matching memory completion",
                    )
                else:
                    require(not completed, "unreported access")
                last, completed = w, None
            s = cpu.s
            require(
                (s.pc, s.seq, s.accesses, s.x, s.mem)
                == (ref.pc, ref.seq, ref.accesses, ref.x, ref.mem),
                "architectural state",
            )
            if r.event and r.event.status != "commit":
                require(
                    not r.pins and not pending and not cpu.bus.payload, "port active at termination"
                )
                return Run(trace, s, r.event.status)

            # At this edge W has advanced the reference. M, if valid, is next.
            p = r.pins
            if p is not None:
                require(m is not None and r.pcs[3] == ref.pc, "wrong transaction owner PC")
                require(
                    not (r.event and r.event.access and r.event.access.kind == "W"),
                    "data port busy with store commit",
                )
                if pending is None:
                    expected = probe_access(ref)
                    require(expected is not None, "unexpected transaction")
                    pending = (m, expected, 0)
                owner, a, age = pending
                require(m == owner and p.tx == ref.accesses, "transaction identity")
                require(
                    (p.address, p.write, p.data)
                    == (a.address, a.kind == "W", a.value if a.kind == "W" else 0),
                    "address, direction or store payload",
                )
                g, delay = waits[p.tx % len(waits)]
                require(
                    (p.req, p.grant, p.reply) == (age <= g, age == g, age == g + delay),
                    "handshake timing",
                )
                require(p.error == (p.reply and fail == (p.tx, a.address)), "response status")
                pending = (owner, a, age + 1)
                if p.reply:
                    if not p.error and a.kind == "R":
                        require(p.read == a.value, "wrong read data")
                    completed = (m, None if p.error else a, p.error)
                    pending = None
            else:
                require(not pending, "transaction vanished")
        except AssertionError as err:
            slots = " ".join(
                f"{stage}=#{t.fid}@{t.pc:04x}" if t else stage + "=-"
                for stage, t in zip("FDXMW", old)
            )
            raise AssertionError(f"cycle {cycle} {slots}: {err}") from err
    # A bounded prefix may end between acceptance and reply, or between M and W.
    return Run(trace, cpu.s, "limit")
