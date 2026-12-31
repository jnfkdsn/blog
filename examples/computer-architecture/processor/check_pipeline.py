"""Small test programs, boundary checks and deliberately broken cores."""

from dataclasses import replace
from itertools import product
import json
from unittest.mock import patch
from unittest import TestCase, main

from check_machine import word_image
from cores import pipeline
from cores.pipe_check import check
from cores.pipeline import Pipeline
from platform32 import ROOT, load
from traces import render

RET = 0x00008067


class PipeTests(TestCase):
    def test_old_and_new_images(self):
        for name in (
            "sum",
            "nested",
            "hand",
            "plus",
            "writers",
            "clash",
            "pair",
            "early",
            "reload",
        ):
            image = load(name)
            for shared, waits in product((False, True), ([(0, 0)], [(0, 3), (2, 0), (1, 2)])):
                with self.subTest(name=name, shared=shared, waits=waits):
                    self.assertEqual(check(image, waits, one_port=shared).status, "end")

    def test_timelines(self):
        image = load("sum")
        for wait, shared, last in [((0, 0), False, 23), ((2, 1), False, 32), ((0, 0), True, 25)]:
            run = check(image, [wait], one_port=shared)
            self.assertEqual((run.state.seq, run.last_commit, len(run.trace)), (15, last, last + 3))
            self.assertEqual(sum(r.action == "load-use" for r in run.trace), 2)
            self.assertEqual(sum(r.action == "fetch-port" for r in run.trace), 3 * shared)

    def test_store_before_load(self):
        run = check(load("reload"))
        self.assertEqual(run.trace[4].action, "store-port")
        self.assertIsNone(run.trace[4].pins)
        self.assertEqual(run.state.mem[0x2000:0x2008], bytes.fromhex("2a0000002a000000"))

    def test_motion_and_fault(self):
        for name, ready, a2, seq in [("pair", 12, 6, 2), ("early", 10, 0, 1)]:
            ok = check(load(name))
            self.assertEqual(ok.last_commit, ready)
            self.assertEqual(ok.state.mem[0x2008], 11)
            stop = check(load(name), fail=(1, 0x2004))
            self.assertEqual((stop.status, stop.state.x[12], stop.state.seq), ("response", a2, seq))

    def test_reply_ahead_of_retirement(self):
        # At edge 5 the first load retires and the next receives a failure.
        cpu = Pipeline(load("early"), fail=(1, 0x2004))
        for _ in range(4):
            cpu.tick()
        self.assertEqual((cpu.bus.tx, cpu.s.accesses), (1, 0))
        edge = cpu.tick()
        self.assertEqual((edge.pins.tx, edge.pins.error, edge.event.seq), (1, True, 0))
        self.assertEqual((cpu.bus.tx, cpu.s.accesses), (2, 1))
        self.assertEqual(cpu.tick().event.status, "response")
        self.assertEqual(cpu.s.accesses, 1)

    def test_oldest_first(self):
        for g, r in product(range(4), repeat=2):
            for fail in (None, (0, 0x2000)):
                run = check(load("clash"), [(g, r)], fail)
                edge = run.trace[4 + g + r]
                self.assertEqual(edge.target, 0x1014)
                self.assertEqual(edge.kill, (5, 4, 3) if fail else (5, 4))
                self.assertEqual(run.state.seq, 1 if fail else 5)
                self.assertEqual(run.state.mem[0x2000], 3 if fail else 42)
                self.assertEqual(run.state.mem[0x2004:0x200C], bytes.fromhex("05000000ffffffff"))
                self.assertEqual(run.trace[4].sources[0].via, "W")
                if g + r:
                    self.assertEqual(edge.sources[0].via, "RF")

    def test_history_and_limits(self):
        for n in range(4):
            run = check(load("revisit"), [(2, 1)], (n, 0x2000))
            self.assertEqual(
                (run.status, run.state.seq, run.state.accesses), ("response", 2 * n, n)
            )
        for k in (5, 6, 7, 8):
            part = check(load("clash"), [(1, 2)], limit=k)
            self.assertEqual((part.status, part.state.seq, part.state.mem[0x2000]), ("limit", 1, 3))

    def test_mask_unused_fields(self):
        # lw t0,0(a0) ; addi t1,zero,5 ; ret. Bits 24:20 == 5, not a source.
        # lw zero,0(a0) ; add t1,zero,zero ; ret. x0 has no writer.
        for x, y in [(0x52283, 0x500313), (0x52003, 0x333)]:
            run = check(word_image([(4096, x), (4100, y), (4104, RET)], [8192]))
            self.assertNotIn("load-use", [t.action for t in run.trace])
            self.assertEqual(run.state.accesses, 1)

    def test_discarded_stop(self):
        # jal zero,+8. The fall-through is a hole, illegal encoding, or bad data read.
        for word in (None, 0xFFFFFFFF, 0x00002283):
            text = [(4096, 0x80006F), (4104, RET)]
            if word is not None:
                text.append((4100, word))
            run = check(word_image(text, probe=True))
            self.assertEqual((run.status, run.state.seq), ("end", 2))
            self.assertFalse(any(r.pins for r in run.trace))

    def test_wrong_end_is_cancelled(self):
        # Jump to the last ROM word, jump back to 0x1004. Sequential F offers END.
        image = word_image([(4096, 0x7FC0006F), (4100, RET), (0x17FC, 0x809FF06F)])
        run = check(image)
        self.assertEqual((run.status, run.state.seq), ("end", 3))
        self.assertTrue(any(r.pcs[1] == 0x1800 and r.slots[1] in r.kill for r in run.trace))

    def test_fault_sites(self):
        for a, why, pc, value in [
            (0x100B, "target_align", 4096, 0x100B),
            (0x1005, "fetch", 4100, 4100),
            (0x1009, "end", 0x1800, 4100),
        ]:
            run = check(word_image([(4096, 0x50567), (4104, RET)], [a]))
            self.assertEqual((run.status, run.state.pc, run.state.x[10]), (why, pc, value))
        for a, status in [(1, "data_align"), (0, "data_range")]:
            bad = check(word_image([(4096, 0x52003), (4100, RET)], [a]))
            self.assertEqual(bad.status, status)
            self.assertFalse(any(r.pins for r in bad.trace))
        self.assertEqual(check(word_image([(4096, 0)], probe=True)).status, "outside_subset")

    def test_saved_rows(self):
        self.assertEqual(
            json.loads(render()), json.loads((ROOT / "results/pipeline.json").read_text())
        )


class BrokenCores(TestCase):
    def test_too_early(self):
        with patch.object(pipeline, "interlock", return_value=False):
            with self.assertRaisesRegex(AssertionError, "cycle 6 .*pending load"):
                check(load("sum"))

    def test_repeat_request(self):
        class Repeat(Pipeline):
            def memory(self, m, busy):
                return super().memory(replace(m, sent=False) if m else None, busy)

        with self.assertRaisesRegex(AssertionError, "cycle 7 .*duplicate request"):
            check(load("clash"), [(1, 2)], core=Repeat)

    def test_missing_flush(self):
        class Keep(Pipeline):
            def tick(self):
                d = self.slots[1]
                r = super().tick()
                if r.action == "redirect" and d:
                    self.slots = (*self.slots[:2], self.decode_slot(d), *self.slots[3:])
                return r

        with self.assertRaisesRegex(AssertionError, "cycle 6 .*killed ID"):
            check(load("clash"), core=Keep)

    def test_wrong_older_source(self):
        good = pipeline.operand

        def backwards(reg, rf, m, w):
            if reg and pipeline.writer(w) == pipeline.writer(m) == reg:
                return good(reg, rf, None, w)
            return good(reg, rf, m, w)

        with patch.object(pipeline, "operand", backwards):
            with self.assertRaisesRegex(AssertionError, "cycle 7 .*expected Event"):
                check(load("writers"))

    def test_hidden_write(self):
        class Extra(Pipeline):
            def commit(self, w):
                self.s.x[7] = 1
                return super().commit(w)

        with self.assertRaisesRegex(AssertionError, "cycle 1 .*architectural state"):
            check(load("hand"), core=Extra)


if __name__ == "__main__":
    main()
