"""Checks for the memory labs, including negative controls and varying programs."""

from itertools import product
from collections import Counter
import json
from pathlib import Path
import random
from unittest import TestCase, main
from unittest.mock import patch

from platform32 import Access, load
from memory.blocking import Timing, simulate
from memory.cache import Cache, Layout, replay
from memory.requests import Request, Service, issue
from storage import experiment, matrix, samples, stride, summary


class Contents(TestCase):
    def test_classification(self):
        for gap, causes in [
            (64, ["cold", "cold", "conflict", "conflict"]),
            (80, ["cold", "cold", "hit", "hit"]),
        ]:
            _, rows = replay(
                load("sum").initial, [Access("R", 8192 + gap * i, 0) for i in (0, 1, 0, 1)]
            )
            self.assertEqual([r[3] for r in rows], causes)
        _, rows = replay(
            load("sum").initial, [Access("R", 8192 + 16 * i, 0) for i in (0, 1, 1, 2, 3, 4, 0)]
        )
        self.assertEqual(rows[-1][2:], (4, "capacity"))

    def test_modes_and_byte_lanes(self):
        rng = random.Random(179)
        ops = [
            Access(
                "W" if i % 3 else "R",
                8192 + 4 * rng.randrange(24),
                rng.randrange(2**32),
                rng.randrange(1, 16) if i % 3 else 15,
            )
            for i in range(80)
        ]
        for write, alloc, policy in product(["through", "back"], (True, False), ["lru", "fifo"]):
            ref = bytearray(load("evict").initial)
            c = Cache(ref, Layout(2, 2, 8, policy, write, alloc))
            for i, a in enumerate(ops):
                h, value = c.access(i, a)
                if a.kind == "W":
                    for j in range(4):
                        if a.mask & (1 << j):
                            ref[a.address + j] = a.value >> (8 * j) & 255
                else:
                    self.assertEqual(
                        value, int.from_bytes(ref[a.address : a.address + 4], "little")
                    )
                self.assertEqual(c.snapshot(), ref)
                if write == "through":
                    self.assertEqual(c.lower, ref)
            c.drain()
            self.assertEqual(c.lower, ref)
            count = len(c.traffic)
            c.drain()
            self.assertEqual(len(c.traffic), count)

    def test_policy_and_observer(self):
        for mode in ("fifo", "lru"):
            c = Cache(load("sum").initial, Layout(1, 2, 16, mode))
            for i, q in enumerate([0, 1, 0]):
                c.access(i, Access("R", 8192 + q * 16, 0))
            before = repr(vars(c))
            c.snapshot()
            self.assertEqual(repr(vars(c)), before)
            self.assertEqual(
                c.access(3, Access("R", 8256, 0))[0].victim, 8192 if mode == "fifo" else 8208
            )

    def test_reject_bad_inputs(self):
        for shape in [(0, 1, 4), (1, -2, 4), (1, 1, 6), (1, 1, 12)]:
            with self.assertRaises(ValueError):
                Layout(*shape)
        c = Cache(load("sum").initial)
        for address in [0x2001, 0x3000, -4, 0x9000]:
            with self.assertRaises(ValueError):
                c.access(0, Access("R", address, 0))


class Machine(TestCase):
    def test_stride_not_conflict(self):
        for gap, misses, last in [(4, 3, 65), (16, 6, 83), (64, 6, 83)]:
            p, r, b, rows = experiment(stride(gap))
            self.assertEqual((p.last_commit, r.last_commit, r.state.x[10]), (47, last, 20))
            self.assertEqual(Counter(x[3] for x in rows), Counter(cold=misses, hit=6 - misses))
            self.assertEqual(len(b.cache.traffic), misses)
            self.assertNotEqual(b.cache.lower, p.state.mem)
            b.cache.drain()
            self.assertEqual(b.cache.lower, p.state.mem)

    def test_mapping_and_edges(self):
        for rows, cols, pitch, height in [(4, 4, 68, 4), (5, 3, 20, 2), (1, 1, 4, 1), (7, 2, 8, 3)]:
            im = matrix(rows, cols, pitch, height)
            p, r, b, observed = experiment(im)
            order = [
                8192 + i * pitch + 4 * j
                for base in range(0, rows, height)
                for j in range(cols)
                for i in range(base, min(rows, base + height))
            ]
            self.assertEqual(
                [x.event.access.address for x in r.trace if x.event and x.event.access], order
            )
            self.assertEqual(r.state.x[10], sum(range(1, rows * cols + 1)))
        self.assertEqual(summary(matrix(4, 4, 68, 4), Timing(Layout(1, 4)))["misses"], 7)

    def test_writeback_not_at_reply(self):
        for cycle, word, lower in [(10, 3, 3), (11, 42, 3), (16, 42, 3), (17, 42, 42)]:
            r, b = simulate(load("evict"), limit=cycle)
            self.assertEqual((r.state.mem[8192], b.cache.lower[8192]), (word, lower))
        p, r, b, rows = experiment(load("evict"))
        self.assertEqual(
            [(t.tx, t.address, t.cycle) for t in b.cache.traffic],
            [(0, 8192, 10), (2, 8192, 17), (2, 8256, 23), (3, 8192, 30)],
        )
        self.assertEqual(r.state.x[12:14], [7, 42])

    def test_fault_does_not_replace(self):
        for tx, a in enumerate([8192, 8196, 8256, 8192]):
            p, r, b, rows = experiment(load("evict"), fail=(tx, a))
            self.assertEqual(r.status, "response")
            self.assertEqual((len(rows), b.tx), (tx, tx + 1))
            self.assertFalse(any(t.tx == tx for t in b.cache.traffic))
            if tx == 2:
                pins = r.trace[12].pins
                self.assertEqual((pins.tx, pins.write, pins.address), (2, False, 0x2040))
                self.assertTrue(pins.req and pins.grant and pins.reply and pins.error)
                self.assertEqual(len(r.trace), 14)
                self.assertEqual((b.cache.lower[8192], b.cache.snapshot()[8192]), (3, 42))
        self.assertEqual(experiment(load("clash"), fail=(0, 8192))[1].state.seq, 1)

    def test_backpressure_and_geometry(self):
        for image in ("reload", "early", "clash", "pair", "nested", "writers", "sum", "evict"):
            for mode in ("lru", "fifo"):
                r, b = simulate(load(image), Timing(Layout(2, 2, 8, mode), 1, 1), one_port=True)
                self.assertEqual(r.status, "end")

    def test_wrong_early_store(self):
        # Inject the error inside M to exercise the normal projection check.
        from memory.blocking import Blocking

        original = Blocking.cycle

        def broken(bus, *args):
            p = original(bus, *args)
            if bus.reservation:
                bus.cache.commit(*bus.reservation)
            return p

        with patch.object(Blocking, "cycle", broken), self.assertRaisesRegex(
            AssertionError, "cycle 10.*projection"
        ):
            simulate(load("evict"))

    def test_missing_traffic(self):
        original = Cache.writeback

        def omit_record(cache, *args):
            original(cache, *args)
            cache.traffic.pop()

        with patch.object(Cache, "writeback", omit_record), self.assertRaisesRegex(
            AssertionError, "lower transactions"
        ):
            simulate(load("evict"))


class Concurrency(TestCase):
    def test_admission_and_reuse(self):
        vs, fs = issue([Request(q) for q in (0, 0, 1, 0)], Service(entries=1, latency=6, burst=2))
        self.assertEqual([(x.admit, x.done) for x in vs], [(0, 6), (1, 6), (6, 12), (7, 8)])
        self.assertEqual(fs[0].targets, [0, 1])
        self.assertEqual(vs[2].stalls, {"entries": 4})
        vs, fs = issue(
            [Request(0), Request(0), Request(1, (1, 0)), Request(2, (1,), 80)], Service(targets=1)
        )
        self.assertEqual((vs[1].kind, vs[2].ready, vs[3].ready), ("hit", 41, 80))
        self.assertEqual(vs[1].stalls, {"targets": 39})

    def test_bank_order(self):
        v, f = issue([Request(i) for i in (0, 2, 4, 1)], Service(banks=2))
        self.assertEqual([m.path for m in f], ["closed", "hit", "conflict", "closed"])
        self.assertEqual([q.done for q in v], [10, 14, 22, 18])
        for banks, channels in product((0, 1, 3), (1, 2)):
            vs, fs = issue([Request(i) for i in range(23)], Service(banks=banks, channels=channels))
            for m in fs:
                self.assertLessEqual(m.ready, m.send)
                self.assertEqual(m.done - m.send, 4)
                for other in fs:
                    if other.enter > m.enter and m.channel == other.channel:
                        self.assertTrue(m.done <= other.send or other.done <= m.send)
                        if banks and m.bank == other.bank:
                            self.assertLessEqual(m.ready, other.start)

    def test_fixed_recurrence(self):
        for e in [1, 4, 10, 20]:
            v, _ = issue([Request(i) for i in range(100)], Service(entries=e))
            expected = []
            for i in range(100):
                # With distinct lines in order: MSHR recycling and return bus.
                earliest = i if i < e else expected[i - e]
                expected.append(max(earliest + 40, expected[-1] + 4 if i else 0))
            self.assertEqual([x.done for x in v], expected)

    def test_bad_graph_and_bound(self):
        with self.assertRaises(ValueError):
            issue([Request(1, (1,))])
        with self.assertRaises(TimeoutError):
            issue([Request(0)], limit=39)

    def test_published_samples(self):
        expected = json.loads((Path(__file__).parent / "results/storage.json").read_text())
        self.assertEqual(samples(), expected)


if __name__ == "__main__":
    main()
