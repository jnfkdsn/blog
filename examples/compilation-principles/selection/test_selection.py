from itertools import product
from math import isnan
from unittest import TestCase

from caller import Client
from compact import Scratch, consume, exact, filtered_sum, positions, scan, serial
from interface import Short, Ticket
from recheck import f32


class SelectionTests(TestCase):
    def test_all_small_masks(self):
        checked = 0
        for n in range(9):
            x = [i % 3 for i in range(n)]
            for mask in product((0, 1), repeat=n):
                expected = serial(x, mask)
                p, total = scan(mask)
                self.assertEqual(total, len(expected))
                self.assertEqual(p, [sum(mask[:i]) for i in range(n)])
                for block in (1, 2, 3, 4, 8):
                    self.assertEqual(exact(x, mask, block), expected)
                self.assertEqual(consume(Scratch(n).select(x, mask)), expected)
                self.assertEqual(filtered_sum(x, mask), sum(v for _, v in expected))
                checked += 1
        self.assertEqual(checked, 511)

    def test_block_transitions(self):
        for n in (127, 128, 129, 300, 16383, 16384):
            x = [i % 5 - 2 for i in range(n)]
            for mask in ([0]*n, [1]*n, [int(i % 3 == 0) for i in range(n)], [0]*(n-1)+[1]):
                local, counts, bases, m = positions(mask, 128)
                self.assertEqual(m, sum(counts))
                self.assertEqual([bases[i//128] + l for i, l in enumerate(local)], scan(mask)[0])
                self.assertEqual(exact(x, mask, 128), serial(x, mask))

    def test_reuse(self):
        area = Scratch(2)
        x = [2, 5]
        owned = exact(x, [1, 1])
        a = area.select(x, [1, 1])
        x[:] = [0, 0]
        self.assertEqual(owned, consume(a))
        b = area.select(x, [0, 1])
        self.assertEqual(consume(b), [(1, 0)])
        self.assertEqual(owned, [(0, 2), (1, 5)])
        with self.assertRaises(RuntimeError):
            a.read(0)
        with self.assertRaises(IndexError):
            b.read(1)
        with self.assertRaises(IndexError):
            b.read(-1)
        with self.assertRaises(ValueError):
            area.select([0]*3, [0]*3)
        self.assertEqual(b.read(0), (1, 0))

    def test_bad_inputs(self):
        for mask in ([0], [0, -1], [2, 1], [1, 0.5]):
            for impl in (serial, exact, filtered_sum, Scratch(2).select):
                with self.assertRaises(ValueError):
                    impl([3, 3], mask)
        with self.assertRaises(ValueError):
            exact([], [], 0)

    def test_numerics(self):
        self.assertEqual(filtered_sum([3.0, float("nan"), 2.0], [1, 0, 1]), 5.0)
        self.assertTrue(isnan(float("nan") * 0))
        p = 2**24
        self.assertEqual(f32(f32(p + 1) - p), 0)
        self.assertEqual(f32(p + f32(1-p)), 1)


class ClientDiagnostics(TestCase):
    # Fixed malformed responses only. The independent Session stays blank.
    def test_wrong_record_and_wrong_slot(self):
        from unittest.mock import Mock
        for slot, item in ((0, (7, 1, 4)), (-1, (7, 0, 4)), (1, (7, 0, 4))):
            stub = Mock()
            stub.free.return_value = 1
            c = Client(lambda slots: stub, 1)
            c.slots[0] = item
            stub.select.return_value = Ticket(1, "key")
            stub.locate.return_value = slot
            with self.assertRaisesRegex(AssertionError, "expected|slot"):
                c.request(7, [4, 4], [1, 0])

    def test_queries_cannot_fill_or_erase_slots(self):
        from unittest.mock import Mock
        for op in ("locate", "free"):
            stub = Mock()
            stub.free.return_value = 1
            c = Client(lambda slots: stub, 1)
            record = (2, 0, 9)
            stub.select.return_value = Ticket(1, "held")
            stub.locate.return_value = 0
            stub.free.side_effect = [1, 0]
            if op == "locate":
                def fill_on_first_read(*args):
                    c.slots[0] = record
                    return 0
                stub.locate.side_effect = fill_on_first_read
            else:
                def write_on_select(*args):
                    c.slots[0] = record
                    return Ticket(1, "held")
                def erase_on_count():
                    if c.slots[0] is None:
                        return 1
                    c.slots[0] = None
                    return 0
                stub.select.side_effect = write_on_select
                stub.free.side_effect = erase_on_count
            with self.subTest(op=op), self.assertRaisesRegex(AssertionError, op + ".*modified slots"):
                c.request(2, [9], [1])

    def test_relocation_is_allowed_between_read_phases(self):
        from unittest.mock import Mock
        stub = Mock()
        stub.free.return_value = 2
        c = Client(lambda slots: stub, 2)
        item = (2, 0, 9)
        c.live[2] = (Ticket(1, "held"), [item])
        stub.free.return_value = 1
        for p in (0, 1):
            c.slots[:] = [item, None] if p == 0 else [None, item]
            stub.locate.return_value = p
            self.assertEqual(c.check(), 1)

    def test_failed_call_must_preserve_held_records_and_capacity(self):
        from unittest.mock import Mock
        for kind in ("clobber", "lost slot", "false success"):
            stub = Mock()
            stub.free.side_effect = [2, 2, 1, 1, 0 if kind == "lost slot" else 1]
            stub.locate.return_value = 0
            c = Client(lambda slots: stub, 2)
            c.slots[0] = (5, 0, 12)
            stub.select.return_value = Ticket(1, "held")
            c.request(5, [12], [1])
            def fail(*args):
                if kind == "clobber":
                    c.slots[0] = (6, 0, 99)
                return Ticket(2, "bad") if kind == "false success" else Short(2)
            stub.select.side_effect = fail
            with self.subTest(kind=kind), self.assertRaisesRegex(AssertionError, "free|expected"):
                c.request(6, [99, 99], [1, 1])

    def test_incorrect_shortage(self):
        from unittest.mock import Mock
        stub = Mock()
        stub.free.return_value = 0
        c = Client(lambda slots: stub, 0)
        stub.select.return_value = Short(1)
        with self.assertRaisesRegex(AssertionError, "expected Short"):
            c.request(8, [4, 4], [1, 1])
        with self.assertRaisesRegex(AssertionError, "expected Ticket"):
            c.request(8, [], [])
