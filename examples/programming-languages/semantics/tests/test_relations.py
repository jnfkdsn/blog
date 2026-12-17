"""Observable results are checked independently of the proposed matching relation."""
from itertools import product
from pathlib import Path
import unittest

from core.counters import (
    Plain, Split, audit, direct, observe_split, plain_step, split_step, violations,
)
from core.effects import emit, evaluate, seq
from core.frames import execute
from core.inference import bind
from core.observations import (
    PICK, Behavior, aliases, behaviors, compare, move, movements, returned, twice_called,
)
from core.terms import FAIL, LOOP, add, let, var, zero
from relations import adaptive, project, records, witness


class Observations(unittest.TestCase):
    def test_context_controls_alias_observation(self):
        for run in (evaluate, execute):
            for write, shared in product((False, True), repeat=2):
                r = run(aliases(shared, write=write))
                self.assertEqual(project(r), ("value", 99 if write and shared else 0, ()))
                self.assertEqual(len(r.store), 1 if shared else 2)

    def test_motion_with_and_without_a_mutating_condition(self):
        v = ("value", 5, ())
        expected = {
            "total": (v, v),
            "output": (v, ("value", 5, (42,))),
            "loop": (v, ("limit", None, ())),
            "overflow": (v, ("error", None, ())),
            "read": (("value", 9, ()), ("value", 2, ())),
        }
        for run in (evaluate, execute):
            results = {name: tuple(project(run(e)) for e in pair) for name, pair in movements()}
            self.assertEqual(results, expected)

    def test_motion_preserves_outer_bindings(self):
        t = var("t")
        for run in (evaluate, execute):
            for value, condition in [(True, t), (0, zero(t))]:
                for term in move(condition, 42):
                    self.assertEqual(project(run(let("t", value, term))), ("value", 42, ()))
            test = zero(add(t, var("t'")))
            for term in move(test, var("t''")):
                closed = let("t", 0, let("t'", 0, let("t''", 42, term)))
                self.assertEqual(project(run(closed)), ("value", 42, ()))

    def test_motion_depends_on_each_call(self):
        for run in (evaluate, execute):
            for alias in (False, True):
                original, moved = map(run, twice_called(alias=alias))
                self.assertEqual(project(original), ("value", 9 if alias else 2, (2,)))
                self.assertEqual(project(moved), ("value", 2, (2,)))
                # Only scalar cells are allocated, in the same order in both programs.
                self.assertEqual(original.store, moved.store)

    def test_sharing_removes_a_behavior(self):
        once = bind("x", PICK, add(var("x"), var("x")))
        twice = add(PICK, PICK)
        self.assertEqual(behaviors(once), {returned(0), returned(2)})
        self.assertEqual(compare(once, twice), {returned(1)})
        self.assertEqual(compare(twice, once), set())

    def test_maximal_paths_and_history(self):
        term = seq(emit(3), ("either", LOOP, ("either", FAIL, emit(PICK))))
        self.assertEqual(behaviors(term), {
            Behavior("diverge", None, (3,)), Behavior("fail", None, (3,)),
            Behavior("return", 0, (3, 0)), Behavior("return", 1, (3, 1)),
        })
        for term, state in [(LOOP, "diverge"), (FAIL, "fail")]:
            self.assertEqual(behaviors(add(term, emit(2))), {Behavior(state)})
        self.assertEqual(behaviors(("either", 0, LOOP)), {returned(0), Behavior("diverge")})


class Counters(unittest.TestCase):
    def test_intermediate_state_and_reference_file(self):
        rows, status = audit(10, (3, 2, "read"))
        self.assertEqual(status, "done")
        self.assertEqual([r["steps"] for r in rows[1:]], [1, 1, 0, 0, 1])
        self.assertEqual([r["rank"] for r in rows[1:]], [0, 2, 1, 0, 0])
        self.assertEqual((rows[3]["base"], rows[3]["delta"], rows[3]["n"]), (15, 5, 15))
        self.assertEqual(rows[-1]["out_t"], [15])
        path = Path(__file__).resolve().parents[1] / "results" / "simulation.json"
        self.assertEqual(path.read_text(encoding="utf-8"), records())

    def test_boundary_and_negative_updates(self):
        for k in (4, -4, -13):
            rows, status = audit(0, (k,))
            self.assertEqual(status, "done")
            self.assertEqual([r["phase"] for r in rows], ["ready", "merge", "clear", "ready"])
            self.assertEqual(rows[-1]["base"], k)
            self.assertEqual(rows[-1]["delta"], 0)

    def test_short_inputs_against_independent_arithmetic(self):
        for length in range(5):
            for ops in product((3, -4, 0, "read"), repeat=length):
                expected = tuple(-1 + sum(k for k in ops[:i] if k != "read")
                                 for i, op in enumerate(ops) if op == "read")
                self.assertEqual(direct(-1, ops), expected)
                self.assertEqual(observe_split(-1, ops), (expected, "done"))
                rows, status = audit(-1, ops)
                self.assertEqual((status, list(violations(rows))), ("done", []))
                self.assertEqual(tuple(v for r in rows for v in r["out_t"]), expected)

    def test_client_determines_next_request(self):
        for z in (-9, -3, 0, 2):
            expected = (["read", -z, "read"], (z, 0)) if z < 0 else (
                ["read", 1, 1, "read"], (z, z + 2))
            self.assertEqual(adaptive(plain_step, Plain(0, z)), expected)
            self.assertEqual(adaptive(split_step, Split(0, z, 0)), expected)

    def test_stop_is_an_independent_obligation(self):
        for prefix in [(), (3,), (-4,), ("read", 6)]:
            ops = prefix + ("read",)
            rows, status = audit(10, ops, "early")
            self.assertEqual(status, "done")
            self.assertEqual(list(violations(rows)), [(len(rows) - 1, "terminal")])
            self.assertEqual(observe_split(10, ops, "early"), (direct(10, prefix), "done"))
            self.assertEqual(len(direct(10, ops)), len(direct(10, prefix)) + 1)
            if not prefix or prefix[-1] != "read":
                self.assertEqual(list(violations(audit(10, prefix, "early")[0])), [])
        self.assertEqual(witness("early")[0], ("read",))
        with self.assertRaisesRegex(ValueError, "terminal"):
            split_step(Split(0, 10, 0), ("read",), "early")

    def test_two_distinct_faults(self):
        ops = (3, 2, "read")
        rows, status = audit(10, ops, "stale")
        self.assertEqual(status, "done")
        self.assertEqual(list(violations(rows)), [(4, "relation"), (5, "relation"), (5, "events")])
        self.assertEqual(observe_split(10, ops, "stale"), ((20,), "done"))
        rows, status = audit(10, ops[:-1], "spin")
        self.assertEqual((status, list(violations(rows))), ("diverge", [(3, "rank")]))
        self.assertEqual(observe_split(10, ops[:-1], "spin"), ((), "diverge"))
        self.assertEqual(witness("spin")[0], (3, 3))
        self.assertEqual(witness("stale")[0], (3, 3, "read"))
        self.assertIsNone(witness(None))
